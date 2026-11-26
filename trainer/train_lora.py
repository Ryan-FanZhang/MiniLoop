import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_miniloop import MiniLoopConfig
from dataset.lm_dataset import SFTDataset
from model.model_lora import save_lora, apply_lora
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, lora_params, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            res = model(input_ids, labels=labels)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = ('_moe' if lm_config.use_moe else '') + (f'_loop{lm_config.num_loops}' if getattr(lm_config, 'num_loops', 1) > 1 else '')
            lora_save_path = f'{args.save_dir}/{args.lora_name}_{lm_config.hidden_size}{moe_suffix}.pth'
            # LoRA: save only the LoRA weights
            save_lora(model, lora_save_path)
            lm_checkpoint(lm_config, weight=args.lora_name, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            model.train()

        del input_ids, labels, res, loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniLoop LoRA Fine-tuning")
    parser.add_argument("--save_dir", type=str, default="../out", help="Output directory")
    parser.add_argument("--lora_rank", default=16, type=int, help="LoRA rank")
    parser.add_argument("--lora_alpha", default=None, type=float, help="LoRA alpha (defaults to rank, i.e. scaling = 1)")
    parser.add_argument("--lora_name", type=str, default="lora_medical", help="LoRA weight name (e.g. lora_identity / lora_medical)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Linear warmup ratio of total steps (0 = off)")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed-precision dtype")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="DataLoader workers")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--log_interval", type=int, default=10, help="Log interval (steps)")
    parser.add_argument("--save_interval", type=int, default=1000, help="Save interval (steps)")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of (unique) layers")
    parser.add_argument('--max_seq_len', default=340, type=int, help="Max sequence length in tokens (1 token ~ 1.5-1.7 Chinese chars)")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE (0 = no, 1 = yes)")
    parser.add_argument('--num_loops', default=1, type=int, help="Number of loops of the shared layer block (1 = plain Transformer)")
    parser.add_argument('--loop_inject', default=1, type=int, choices=[0, 1], help="Re-inject input embeddings on every loop (0 = no, 1 = yes)")
    parser.add_argument("--data_path", type=str, default="../dataset/lora_medical.jsonl", help="LoRA data path")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="Initial weight (default full_sft)")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto-detect checkpoint and resume (0 = no, 1 = yes)")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniLoop-LoRA", help="wandb project name")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile (0 = no, 1 = yes)")
    args = parser.parse_args()

    # ========== 1. init environment and random seed ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. directories, model config, checkpoint lookup ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniLoopConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe), num_loops=args.num_loops, loop_inject=bool(args.loop_inject))
    ckp_data = lm_checkpoint(lm_config, weight=args.lora_name, save_dir='../checkpoints') if args.from_resume==1 else None
    
    # ========== 3. mixed precision ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniLoop-LoRA-{args.lora_name}-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. model, apply LoRA, freeze non-LoRA params ==========
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    apply_lora(model, rank=args.lora_rank, lora_alpha=args.lora_alpha)
    
    # count parameters
    total_params = sum(p.numel() for p in model.parameters())
    lora_params_count = sum(p.numel() for name, p in model.named_parameters() if 'lora' in name)
    Logger(f"LLM params: {total_params / 1e6:.3f} M")
    Logger(f"LoRA params: {lora_params_count / 1e6:.3f} M")
    Logger(f"LoRA param ratio: {lora_params_count / total_params * 100:.2f}%")
    
    # freeze non-LoRA params, collect LoRA params
    lora_params = []
    for name, param in model.named_parameters():
        if 'lora' in name:
            param.requires_grad = True
            lora_params.append(param)
        else:
            param.requires_grad = False
    
    # ========== 6. data and optimizer ==========
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(lora_params, lr=args.learning_rate)
    
    # ========== 7. restore from checkpoint ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'], strict=False)
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 8. compile and DDP wrap ==========
    if args.use_compile == 1:
        args.use_compile = 0
        Logger('[LoRA] monkey-patched forward is incompatible with torch.compile; use_compile disabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 9. train ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping the first {start_step} steps, starting at step {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, lora_params, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), lora_params, 0, wandb)
    
    # ========== 10. tear down distributed ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()