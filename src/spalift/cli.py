"""Command line interface for the approved experimental SpaLIFT baseline."""
import argparse
import json
import torch
from .config import RunConfig
from .trainer import train,export

def main(argv=None):
    parser=argparse.ArgumentParser(description='SpaLIFT Laplace transport baseline')
    commands=parser.add_subparsers(dest='command',required=True)
    training=commands.add_parser('train')
    training.add_argument('--config',required=True)
    training.add_argument('--device')
    training.add_argument('--output-dir')
    for name in ('generate','encode','correspondence'):
        p=commands.add_parser(name)
        p.add_argument('--checkpoint',required=True)
        p.add_argument('--source',required=True)
        p.add_argument('--source-modality',required=True,choices=['rna','atac'])
        p.add_argument('--output',required=True)
        p.add_argument('--device',default='cpu')
        p.add_argument('--batch-size',type=int,default=64)
        if name!='encode':
            p.add_argument('--target-modality',required=True,choices=['rna','atac'])
            p.add_argument('--target-slice',required=True)
        if name=='generate': p.add_argument('--steps',type=int)
        if name=='correspondence':
            p.add_argument('--target',required=True)
            p.add_argument('--source-slice',help='Source slice ID in the H&E manifest')
            p.add_argument('--he-manifest',help='JSON manifest required for H&E-enabled correspondence')
    args=parser.parse_args(argv)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if args.command=='train':
        cfg=RunConfig.load(args.config)
        if args.device: cfg.device=args.device
        if args.output_dir: cfg.output_dir=args.output_dir
        result=train(cfg)
        summary_keys=(('status','total_updates','checkpoint_selection') if cfg.max_updates is not None
                      else ('status','best_epoch','best_validation_loss'))
        print(json.dumps({k:result[k] for k in summary_keys},indent=2))
    else:
        result=export(args.checkpoint,source_path=args.source,source_modality=args.source_modality,
                      output_path=args.output,kind=args.command,device=args.device,batch_size=args.batch_size,
                      target_modality=getattr(args,'target_modality',None),target_slice=getattr(args,'target_slice',None),
                      source_slice=getattr(args,'source_slice',None),he_manifest=getattr(args,'he_manifest',None),
                      target_path=getattr(args,'target',None),steps=getattr(args,'steps',None))
        print(result)
    return 0
