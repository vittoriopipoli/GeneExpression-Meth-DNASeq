import sys
import os
import argparse
import logging
import logging.config
import shutil
import yaml
import random
import time
from datetime import date, datetime

import numpy as np
import torch
from torchvision import transforms

from hashlib import shake_256
from munch import munchify, unmunchify
import wandb
from torch.utils.data import Dataset, DataLoader, Subset, SequentialSampler, SubsetRandomSampler
from model.model_manager import ModelManager
from dataloader.dataloader_kipoiseq import GeneExpressionDataset

# used to generate random names that will be appended to the
# experiment name
def timehash():
    t = time.time()
    t = str(t).encode()
    h = shake_256(t)
    h = h.hexdigest(5)  # output len: 2*5=10
    return h.upper()


def setup(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    start_time = time.time()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    hostname = os.environ.get("HOSTNAME", 'unknown')
    logging.info(f"HOSTNAME: {hostname}")

    # Parse arguments
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("-c", "--config", default="config.yaml",
                            help="the config file to be used to run the experiment", required=True)
    arg_parser.add_argument("--verbose", action='store_true', help="Log also to stdout")
    arg_parser.add_argument("--debug", action='store_true', help="debug, no wandb")
    arg_parser.add_argument("--project_dir", default="./results",
                            type=str, help="Folder where to store the execution")
    arg_parser.add_argument("--seed", default=None, type=int, help="Random Seed")                            
    args = arg_parser.parse_args()

    # check if the config files exists
    if not os.path.exists(args.config):
        logging.info("Config file does not exist: {}".format(args.config))
        raise SystemExit

    # Munchify the dict to access entries with both dot notation and ['name']
    logging.info(f'Loading the config file...')
    config = yaml.load(open(args.config, "r"), yaml.FullLoader)
    config = munchify(config)

    if args.seed != None:
        config.seed = args.seed

    for k, v in config.items():
        pad = ' '.join(['' for _ in range(25-len(k))])
        logging.info(f"{k}:{pad} {v}")


    # Setup to be deterministic
    logging.info(f'setup to be deterministic')
    setup(config.seed)

    if args.debug:
        os.environ['WANDB_DISABLED'] = 'true'

    if config.model.kwargs.features_meth == True:
        exp_type = 'meth'
    else:
        exp_type = 'seq'

    # start wandb
    seq_len = getattr(config.model.kwargs, "seq_len", "")
    wandb.init(
        project="geneexpression",
        entity="organization_",
        name=f"{config.model.name}_{seq_len}_{config.data_loader.label_column}_seed{config.seed}_{exp_type}",
        config=unmunchify(config),
        mode=config.wandb.mode,
        settings=wandb.Settings(_service_wait=900)
    )

    # Check if project_dir exists
    if not os.path.exists(args.project_dir):
        logging.error("Project_dir does not exist: {}".format(config.project_dir))
        raise SystemExit

    # check if preprocessing is set and file exists
    logging.info(f'loading preprocessing')
    if config.data_loader.preprocessing is None:
        preprocessing = []
    elif not os.path.exists(config.data_loader.preprocessing):
        logging.error("Preprocessing file does not exist: {}".format(config.data_loader.preprocessing))
        preprocessing = []
    else:
        with open(config.data_loader.preprocessing, 'r') as preprocessing_file:
            preprocessing = yaml.load(preprocessing_file, yaml.FullLoader)
            preprocessing = munchify(preprocessing)

    # check if augmentation is set and file exists
    logging.info(f'loading augmentation')
    if config.data_loader.augmentation is None:
        augmentation = []
    elif not os.path.exists(config.data_loader.augmentation):
        logging.error("augmentation file does not exist: {}".format(config.data_loader.augmentation))
        augmentation = []
    else:
        with open(config.data_loader.augmentation, 'r') as augmentation_file:
            augmentation = yaml.load(augmentation_file, yaml.FullLoader)
            augmentation = munchify(augmentation)
    # make title unique to avoid overriding
    todays_date = date.today()
    now = datetime.now()
    config.title = f'{config.title}_YY{todays_date.year}-MM{str(todays_date.month).zfill(2)}-DD{str(todays_date.day).zfill(2)}-HH{now.hour:02}-MM{now.minute:02}_{timehash()}'
    parent_directory = os.path.join(args.project_dir, config.title)
    checkpoint_model = os.path.join(parent_directory, 'checkpoint.pt')
    os.makedirs(parent_directory, exist_ok=True)
    logging.info(f'project directory: {parent_directory}')

    # Setup logger's handlers
    file_handler = logging.FileHandler(os.path.join(parent_directory, 'output.log'))
    log_format = logging.Formatter('%(asctime)s:%(levelname)s:%(message)s')
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)

    if args.verbose:
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setFormatter(log_format)
        logger.addHandler(stdout_handler)

    # Copy config file to project_dir, to be able to reproduce the experiment
    copy_config_path = os.path.join(parent_directory, 'config.yaml')
    shutil.copy(args.config, copy_config_path)


    # CREATE DATALOADERS5
    dataset = GeneExpressionDataset(
                                    datapath=config.data_loader.datapath,
                                    fasta_file=config.data_loader.fasta_file,
                                    k1=config.data_loader.k1, 
                                    k2=config.data_loader.k2, 
                                    xpresso_split=config.data_loader.xpresso_split, 
                                    load_in_RAM=config.data_loader.load_in_RAM, 
                                    use_HyenaTokenizer=config.data_loader.use_HyenaTokenizer, 
                                    label_column=config.data_loader.label_column,
                                    meth_column=config.data_loader.meth_column,
                                    use_sequences=getattr(config.data_loader, "use_sequences", True),
                                    exclude_chrX_and_chrY=getattr(config.data_loader, "exclude_chrX_and_chrY", False)
                                    )
    print('dataset', dataset)
    # Predefined indexes for train, validation, and test sets
    train_indexes = dataset.get_train_indexes()
    print(train_indexes)
    val_indexes = dataset.get_val_indexes()
    print(val_indexes)
    test_indexes = dataset.get_test_indexes()
    print(test_indexes)

    if config.data_loader.load_in_RAM:
        num_workers = config.data_loader.num_workers
    else:
        num_workers = 1
    train_dataloader = DataLoader(Subset(dataset, train_indexes), batch_size=config.data_loader.batch_size, shuffle=True, drop_last=True, pin_memory=True, num_workers=num_workers, prefetch_factor=4)
    val_dataloader = DataLoader(Subset(dataset, val_indexes), batch_size=config.data_loader.batch_size, shuffle=False, pin_memory=True, num_workers=num_workers, prefetch_factor=4)
    test_dataloader = DataLoader(Subset(dataset, test_indexes), batch_size=config.data_loader.batch_size, shuffle=False, pin_memory=True, num_workers=num_workers, prefetch_factor=4)
    

    if config.scheduler.name=="OneCycleLR":
        steps_per_epoch  = len(train_dataloader)
        config.scheduler["steps_per_epoch"]=steps_per_epoch
        
    mm = ModelManager(config)

    if config.trainer.reload:
        if not os.path.exists(config.trainer.checkpoint):
            logging.error(f'Checkpoint file does not exist: {config.trainer.checkpoint}')
            raise SystemExit
        else:
            try:
                mm.load_checkpoint(config.trainer.checkpoint, device=config.model.device)
            except Exception as e:
                mm.reload_net(config.trainer.checkpoint, device=config.model.device) # legacy method, to be removed in the future
                print(f"Model weights reloaded from {config.trainer.checkpoint} using reload_net method. Exception: {e}")
    if config.trainer.reload and not os.path.exists(config.trainer.checkpoint):
        logging.error(f'Checkpoint file does not exist: {config.trainer.checkpoint}')
        raise SystemExit
    # Train the model
    if config.trainer.do_train:
        logging.info('Training...')
        mm.train(train_dataloader, val_dataloader, test_dataloader, debug=args.debug, checkpoint=checkpoint_model, device=config.model.device)
        mm.evaluate(test_dataloader, checkpoint=checkpoint_model, best=True, device=config.model.device, path=f"{parent_directory}")

    # Test the model
    if config.trainer.do_test:
        logging.info('Testing the model...')
        mm.evaluate(test_dataloader, checkpoint=config.trainer.checkpoint, best=True, device=config.model.device, path=f"{parent_directory}")

    # Test the model
    if config.trainer.do_inference:
        logging.info('Inference...')
        mm.evaluate(test_dataloader, checkpoint=config.trainer.checkpoint, device=config.model.device, path=f"{parent_directory}")

    end_time = time.time() 
    execution_time = end_time - start_time
    days = execution_time // (24 * 3600)
    hours = (execution_time % (24 * 3600)) // 3600
    minutes = (execution_time % 3600) // 60
    seconds = execution_time % 60
    print(f"########################\n\n\nThe program took (DD--HH:MM:SS) {int(days)}-{int(hours)}:{int(minutes)}:{int(seconds)} to run.\n\n\n#################################")     
    wandb.finish()
