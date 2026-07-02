import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch
from torch import nn
import torch.optim as optim
from torch.backends import cudnn
import wandb
import logging
from .xpresso import Xpresso
from .CoTraGE import CoTraGE
from .standalone_hyenadna import HyenaDNAModel
from .OEF_Meth import OEF_Meth
from .layers.LearnedBatchNorm import LearnedEpsBatchNorm1d
from scipy import stats
from utils.plot import plot_r2
import math

DEBUG_BATCHES = 4


class ModelManager():
    def __init__(self,
                 config
                 ):
        self.config = config
        self.device = config.model.device
        self.real_batch_size = config.data_loader.real_batch_size
        self.NUM_ACCUMULATION_STEPS = self.real_batch_size//config.data_loader.batch_size

        self.net = self.__build__() #

        self.net.to(self.device)

        if self.config.data_loader.batch_size <= self.config.data_loader.real_batch_size:
            reduction = 'mean'
        else:
            reduction = 'none'
            self.num_replicas = self.config.data_loader.batch_size // self.config.data_loader.real_batch_size
        self.loss_function = nn.MSELoss(reduction=reduction)
        self.parameters_to_optimize = self.net.parameters()
        self.optimizer = self.__getOptimizer__()
        self.scheduler = self.__getScheduler__()
        wandb.watch(self.net, log_freq=65)

        # logging.info(f"\nParameters:\n")
        # for k, v in vars(self).items():
        #     pad = ' '.join(['' for _ in range(25-len(k))])
        #     logging.info(k, f" :{pad}", v)

    def __build__(self):
        if self.config.model.name == "Xpresso":
            model = Xpresso(**self.config.model.kwargs)
            return model 
        elif self.config.model.name == "CoTraGE":
            model = CoTraGE(**self.config.model.kwargs).to("cuda")
            return model   
        elif self.config.model.name == "HyenaDNA":
            model = HyenaDNAModel(**self.config.model.kwargs).to("cuda")
            # model.model_summary()
            return model   
        elif self.config.model.name == "OEF_Meth":
            model = OEF_Meth(**self.config.model.kwargs).to("cuda")
            # model.model_summary()
            return model
        else:
            raise Exception(f"{self.config.model.name} is not supported!")

    def __getOptimizer__(self):
        if self.config.optimizer.name == "Adam":
            return optim.Adam(self.parameters_to_optimize,
                              lr=self.config.optimizer.learning_rate,
                              weight_decay=self.config.optimizer.weight_decay,
                            #   eps=1e-07,
                              )
        if self.config.optimizer.name == "AdamW":
            return optim.AdamW(self.parameters_to_optimize,
                              lr=self.config.optimizer.learning_rate,
                              weight_decay=self.config.optimizer.weight_decay,
                            #   eps=1e-07,
                              )        
        if self.config.optimizer.name == "RAdam":
            return optim.RAdam(self.parameters_to_optimize,
                              lr=self.config.optimizer.learning_rate,
                              weight_decay=self.config.optimizer.weight_decay,
                            #   eps=1e-07,
                              )        
        elif self.config.optimizer.name == 'SGD':
            return optim.SGD(params=self.parameters_to_optimize, lr=self.config.optimizer.learning_rate, 
                             weight_decay=self.config.optimizer.weight_decay, 
                             momentum=self.config.optimizer.momentum)        
        else:
            raise Exception(f"{self.config.optimizer.name} is not supported!")

    def __getScheduler__(self):
        if self.config.scheduler.name == "OneCycleLR":
            self.kwargs = {
                'max_lr': self.config.optimizer.learning_rate,
                'total_steps': self.config.scheduler.steps_per_epoch*self.config.trainer.epochs,
                'steps_per_epoch': self.config.scheduler.steps_per_epoch,
                'epochs': self.config.trainer.epochs,
                'pct_start': self.config.scheduler.pct_start,
                'final_div_factor': 1e8,  
                'anneal_strategy': 'linear',
                #'three_phase': False, # True 
            }
            return torch.optim.lr_scheduler.OneCycleLR(self.optimizer, **self.kwargs)
        elif self.config.scheduler.name == 'MultiStepLR':
            self.kwargs = {
                    'milestones':  self.config.scheduler.milestones,
                    'gamma': self.config.scheduler.gamma,
                    }
            return torch.optim.lr_scheduler.MultiStepLR(self.optimizer, **self.kwargs)
        else:
            raise Exception(f"{self.config.scheduler.name} is not supported!")

    def reload_net(self, path, device='cuda'): # legacy method, to be removed in the future
        if device == 'cuda':
            logging.info(f'\nRestoring model weigths from: {path}')
            self.net = torch.load(path)
        else:
            logging.info(f'\nRestoring model weigths from: {path}')
            self.net = torch.load(path, map_location=torch.device('cpu'))
        # save a corrected version of the model weights to the same path with different name
        corrected_path = path.replace('.pt', '_corrected.pt')
        logging.info(f'\nSaving corrected model weights to: {corrected_path}')
        torch.save({"state_dict": self.net.state_dict()}, corrected_path)

    def load_checkpoint(self, path, device='cpu'):
        if device == 'cuda':
            weights = torch.load(path)["state_dict"] 
            self.net.load_state_dict(weights, strict=False) 
        else:
            weights   =  torch.load(path, map_location=torch.device(device))["state_dict"] 
            self.net.load_state_dict(weights, strict=False) 

    def train(self, train_dataloader, eval_dataloader, test_dataloader=None, checkpoint="example/nn_model.pt", device="cuda", debug=False):
        cudnn.benchmark = False
        trainLoss = []
        validationLoss = []
        testLoss = []
        lowest_val_loss = np.Inf
        STOP = False

        for epoch in range(self.config.trainer.epochs):
            if STOP:
                logging.info(f'\nSTOPPED at epoch {epoch}')
                break
            logging.info('\nStarting epoch {}/{}, LR = {}'.format(epoch + 1, self.config.trainer.epochs,
                                                                  self.scheduler.get_last_lr()))
            tloss = []

            batch_numb = 0
            predictions = []
            gt = []
            self.net.train()
            for idx, batch in tqdm(enumerate(train_dataloader)):
                if debug and batch_numb == DEBUG_BATCHES:
                    print("DEBUG_BATCHES value reached")
                    break
                batch_data = batch['input']  
                labels = batch['label'].float() 
                batch_data = {key: value.to(device) for key, value in batch_data.items()} 
                labels = labels.to(device)                
                
                outputs = self.net(batch_data)

                predictions+=outputs.detach().view(-1).tolist()
                gt+=labels.detach().view(-1).tolist()
                
                if self.config.data_loader.batch_size <= self.config.data_loader.real_batch_size:
                    loss = self.loss_function(outputs, labels.reshape(-1,1))
                    loss = loss / self.NUM_ACCUMULATION_STEPS
                    tloss.append(loss.item()*self.NUM_ACCUMULATION_STEPS)
                    loss.backward()
                    if ((idx + 1) % self.NUM_ACCUMULATION_STEPS == 0):
                        self.optimizer.step()    
                        self.optimizer.zero_grad()
                    if self.config.scheduler.batch_step:                   
                        self.scheduler.step()
                else:
                    loss = self.loss_function(outputs, labels.reshape(-1,1))                      
                    loss_reshaped = loss.view(-1, 16)
                    loss_mean = loss_reshaped.mean(dim=1, keepdim=True)
                    loss_mean_sum = loss_mean.sum() / self.num_replicas
                    loss_mean_sum.backward()
                    self.optimizer.step()  
                    self.optimizer.zero_grad() 
                    tloss.append(loss_mean.detach().mean().item())
                    if self.config.scheduler.batch_step:   
                        self.scheduler.step()                
                batch_numb += 1
            tloss = np.array(tloss)
            tloss = np.mean(tloss)
            trainLoss.append(tloss)
            slope, intercept, r_value, p_value, std_err = stats.linregress(predictions, gt) 
            pearson, _ = stats.mstats.pearsonr(predictions, gt)
            spearman = stats.spearmanr(predictions, gt)[0]
            train_R2 = r_value**2
            train_pearson = pearson
            train_spearman = spearman

            self.net.eval()
            vloss = []
            vlossWeights = []
            predictions = []
            gt = []
            batch_numb = 0
            with torch.inference_mode():
                for batch in tqdm(eval_dataloader):
                    if debug and batch_numb == DEBUG_BATCHES:
                        break
                    batch_data = batch['input']
                    labels = batch['label']
                    batch_data = {key: value.to(device) for key, value in batch_data.items()} 
                    labels = labels.to(device)
                    outputs = self.net(batch_data)
                    predictions+=outputs.detach().view(-1).tolist()
                    gt+=labels.detach().view(-1).tolist()
                    loss = self.loss_function(outputs, labels.reshape(-1,1))
                    if self.config.data_loader.batch_size <= self.config.data_loader.real_batch_size:
                        vloss.append(loss.item())
                    else:
                        vloss.append(loss.detach().mean().item())
                    vlossWeights.append(batch_data["sequence"].size(dim=0))
                    batch_numb += 1
            vloss = np.array(vloss)
            vloss = np.average(vloss, weights=vlossWeights)
            validationLoss.append(vloss)
            are_all_equal = all(x == predictions[0] for x in predictions)
            if are_all_equal:
                r_value = 0
            else:
                slope, intercept, r_value, p_value, std_err = stats.linregress(predictions, gt) 
            pearson, _ = stats.mstats.pearsonr(predictions, gt)
            spearman = stats.spearmanr(predictions, gt)[0]
            val_R2 = r_value**2
            val_pearson = pearson
            val_spearman = spearman
            plt = plot_r2(predictions, gt, title=f"Validation Gene Expression Epoch {epoch+1}", save=False)

            to_log = {
                    f'Epoch': epoch + 1,
                    f'LR': self.optimizer.param_groups[0]['lr'],
                    f'Train/Loss': tloss,
                    f'Train/R2': train_R2,
                    f'Train/Pearson': train_pearson,
                    f'Train/Spearman': train_spearman,
                    f'Valid/Loss': vloss,
                    f'Valid/R2': val_R2,
                    f'Valid/Pearson': val_pearson,
                    f'Valid/Spearman': val_spearman,
                    f'Valid/GeneExpressionScatter': wandb.Image(plt),     
                    }

            if test_dataloader is not None:
                self.net.eval()
                ttloss = []
                ttlossWeights = []
                predictions = []
                gt = []
                batch_numb = 0
                with torch.inference_mode():
                    for batch in tqdm(test_dataloader):
                        if debug and batch_numb == DEBUG_BATCHES:
                            break
                        batch_data = batch['input']
                        labels = batch['label']
                        batch_data = {key: value.to(device) for key, value in batch_data.items()} 
                        labels = labels.to(device)
                        outputs = self.net(batch_data)
                        predictions+=outputs.detach().view(-1).tolist()
                        gt+=labels.detach().view(-1).tolist()
                        loss = self.loss_function(outputs, labels.reshape(-1,1))
                        if self.config.data_loader.batch_size <= self.config.data_loader.real_batch_size:
                            ttloss.append(loss.item())
                        else:
                            ttloss.append(loss.detach().mean().item())
                        ttlossWeights.append(batch_data["sequence"].size(dim=0))
                        batch_numb += 1
                ttloss = np.array(ttloss)
                ttloss = np.average(ttloss, weights=ttlossWeights)
                testLoss.append(ttloss)
                are_all_equal = all(x == predictions[0] for x in predictions)
                if are_all_equal:
                    r_value = 0
                else:
                    slope, intercept, r_value, p_value, std_err = stats.linregress(predictions, gt) 
                pearson, _ = stats.mstats.pearsonr(predictions, gt)
                spearman = stats.spearmanr(predictions, gt)[0]
                test_R2 = r_value**2
                test_pearson = pearson
                test_spearman = spearman

                test_log = {
                    f'Test/Loss': ttloss,
                    f'Test/R2': test_R2,
                    f'Test/Pearson': test_pearson,
                    f'Test/Spearman': test_spearman,        
                    } 
                to_log.update(test_log)  
            
            if hasattr(self.net, 'batchnorm'):
                if isinstance(self.net.batchnorm, nn.BatchNorm1d) or isinstance(self.net.batchnorm, LearnedEpsBatchNorm1d):
                    batch_log = {
                        'BatchNorm1d/running_mean': wandb.Histogram(self.net.batchnorm.running_mean.detach().cpu().numpy()),
                        'BatchNorm1d/running_var':  wandb.Histogram(self.net.batchnorm.running_var.detach().cpu().numpy())
                    }
                    to_log.update(batch_log) 
                    if isinstance(self.net.batchnorm, LearnedEpsBatchNorm1d):
                        batch_log = {
                            'LearnedEpsBatchNorm1d/eps': self.net.batchnorm.eps.item(),
                            'LearnedEpsBatchNorm1d/softplus(eps)': math.exp(self.net.batchnorm.eps.item()),
                        }
                        to_log.update(batch_log) 
                   
            wandb.log(to_log)     
      
            plt.close()
            del plt
            if self.config.scheduler.batch_step==None or self.config.scheduler.batch_step==False:
                self.scheduler.step()
            # Early stopping
            if vloss < lowest_val_loss:
                lowest_val_loss = vloss
                patience_counter = 0
                lowest_val_loss_epoch = epoch + 1
                logging.info(
                    f"############################################ New lowest_val_loss reached: {lowest_val_loss} #########################")
                # torch.save(self.net, checkpoint) legacy method, to be removed in the future
                torch.save({"state_dict": self.net.state_dict()}, checkpoint)
                wandb.run.summary["Lowest_Validation_Loss/Epoch"] = lowest_val_loss_epoch
                wandb.run.summary["Lowest_Validation_Loss/Validation_Loss"] = lowest_val_loss
                wandb.run.summary["Lowest_Validation_Loss/Validation_R2"] = val_R2
                wandb.run.summary["Lowest_Validation_Loss/Validation_Pearson"] = val_pearson
                wandb.run.summary["Lowest_Validation_Loss/Validation_Spearman"] = val_spearman
            elif patience_counter == self.config.trainer.patience:
                logging.info(f"End of training phase - Patience threshold reached\nWeights Restored from Lowest val_loss epoch: {lowest_val_loss_epoch}\nlowest_val_loss: {lowest_val_loss}")
                STOP = True
            else:
                patience_counter += 1

    def evaluate(self, test_dataloader, checkpoint=None, device="cuda", best=False, path=""):
        cudnn.benchmark = False
        logging.info("test")
        if best:
            # net = torch.load(checkpoint)
            try:
                self.load_checkpoint(checkpoint, device=device)
                net = self.net
            except Exception as e:
                self.reload_net(checkpoint, device=device) # legacy method, to be removed in the future
                net = self.net
                logging.info(f"Model weights reloaded from {checkpoint} using reload_net method. Exception: {e}")
            logging.info("\n Evalate best model")
        else:
            net = self.net
            logging.info("\n Evalate last model")
        net = net.to(device)
        net.eval()
        tloss = []
        tlossWeights = []
        predictions = []
        gt = []
        with torch.inference_mode():
            for batch  in test_dataloader:
                # batch_data = torch.squeeze(batch_data, 0)
                batch_data = batch['input']
                labels = batch['label']
                batch_data = {key: value.to(device) for key, value in batch_data.items()} 
                labels = labels.to(device)
                outputs = net(batch_data)
                predictions+=outputs.detach().view(-1).tolist()
                gt+=labels.detach().view(-1).tolist()
                loss = self.loss_function(outputs, labels.reshape(-1,1))
                if self.config.data_loader.batch_size <= self.config.data_loader.real_batch_size:
                    tloss.append(loss.item())
                else:
                    tloss.append(loss.detach().mean().item())
                tlossWeights.append(batch_data["sequence"].size(dim=0))

        tloss = np.array(tloss)
        tloss = np.average(tloss, weights=tlossWeights)        

        are_all_equal = all(x == predictions[0] for x in predictions)
        if are_all_equal:
            r_value = 0
        else:
            slope, intercept, r_value, p_value, std_err = stats.linregress(predictions, gt)

        pearson, _ = stats.mstats.pearsonr(predictions, gt)
        spearman = stats.spearmanr(predictions, gt)[0]
        test_R2 = r_value**2
        test_pearson = pearson
        test_spearman = spearman

        if best:
            wandb.run.summary["Lowest_Validation_Loss/Test_Loss"] = tloss
            wandb.run.summary["Lowest_Validation_Loss/Test_R2"] = test_R2
            wandb.run.summary["Lowest_Validation_Loss/Test_Pearson"] = test_pearson
            wandb.run.summary["Lowest_Validation_Loss/Test_Spearman"] = test_spearman

        plt = plot_r2(predictions, gt, title="Test Gene Expression Epoch", path=path)
        # data = [[x, y] for (x, y) in zip(predictions, gt)]
        # table = wandb.Table(data=data, columns=["predictions", "labels"])
        # wandb.log({"Gene Expression": wandb.plot.scatter(table, "predictions", "labels")})
        wandb.log({"Lowest_Validation_Loss/GeneExpressionScatter": wandb.Image(plt)})
        plt.close()
        del plt

        # wandb.log({'heatmap_with_text': wandb.plots.HeatMap(x_labels, y_labels, scores, show_text=False)})
