# diffgen/cli.py

import argparse
import torch
from pathlib import Path
import matplotlib.pyplot as plt

from diffgen.score_models import UNet
from diffgen.diffusion import VarianceExploding, VariancePreserving, SubVP
from diffgen.samplers import EulerMaruyama, PredictorCorrector, ProbabilityFlow, ExponentialIntegrator
from diffgen.schedules import LinearSchedule, CosineSchedule
from diffgen.utils import plot_samples, denormalize_images

def parse_args():
    parser = argparse.ArgumentParser(description='DiffGen: Diffusion-based generative model CLI')
    parser.add_argument('--model', type=str, required=True, help='Path to pretrained model')
    parser.add_argument('--output', type=str, default='samples', help='Output directory for generated samples')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size for generation')
    parser.add_argument('--img-size', type=int, default=64, help='Image size (square)')
    parser.add_argument('--num-samples', type=int, default=16, help='Number of samples to generate')
    parser.add_argument('--diffusion', type=str, default='vp', choices=['ve', 'vp', 'sub_vp'], 
                        help='Diffusion process type')
    parser.add_argument('--sampler', type=str, default='euler', 
                        choices=['euler', 'pc', 'ode', 'exponential'], help='Sampling method')
    parser.add_argument('--steps', type=int, default=50, help='Number of sampling steps')
    parser.add_argument('--schedule', type=str, default='cosine', choices=['linear', 'cosine'], 
                        help='Noise schedule')
    parser.add_argument('--class-label', type=int, default=None, help='Class label for conditional generation')
    parser.add_argument('--cuda', action='store_true', help='Use CUDA for generation')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    if args.cuda and torch.cuda.is_available():
        device = 'cuda'
        torch.cuda.manual_seed(args.seed)
    else:
        device = 'cpu'
    
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load model
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading model from {model_path}...")
    model = UNet(in_channels=3, out_channels=3, num_classes=None if args.class_label is None else 1000)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Initialize diffusion process
    diffusion_processes = {
        've': VarianceExploding(device=device),
        'vp': VariancePreserving(device=device),
        'sub_vp': SubVP(device=device)
    }
    diffusion = diffusion_processes[args.diffusion]
    print(f"Using {args.diffusion} diffusion process")
    
    # Initialize noise schedule
    schedules = {
        'linear': LinearSchedule(),
        'cosine': CosineSchedule()
    }
    schedule = schedules[args.schedule]
    print(f"Using {args.schedule} noise schedule")
    
    # Initialize sampler
    samplers = {
        'euler': EulerMaruyama(model, diffusion, steps=args.steps),
        'pc': PredictorCorrector(model, diffusion, steps=args.steps),
        'ode': ProbabilityFlow(model, diffusion, steps=args.steps),
        'exponential': ExponentialIntegrator(model, diffusion, steps=args.steps)
    }
    sampler = samplers[args.sampler]
    print(f"Using {args.sampler} sampler with {args.steps} steps")
    
    # Prepare class labels if needed
    class_labels = None
    if args.class_label is not None:
        class_labels = torch.full((args.batch_size,), args.class_label, device=device)
        print(f"Generating samples for class {args.class_label}")
    
    # Generate samples
    total_batches = (args.num_samples + args.batch_size - 1) // args.batch_size
    all_samples = []
    
    print(f"Generating {args.num_samples} samples...")
    with torch.no_grad():
        for i in range(total_batches):
            batch_size = min(args.batch_size, args.num_samples - i * args.batch_size)
            if batch_size <= 0:
                break
                
            shape = (batch_size, 3, args.img_size, args.img_size)
            samples = sampler.sample(shape, class_labels=class_labels)
            all_samples.append(samples.cpu())
            
            # Save individual samples from this batch
            for j in range(batch_size):
                img_idx = i * args.batch_size + j
                img = denormalize_images(samples[j].unsqueeze(0)).squeeze(0)
                save_path = output_dir / f"sample_{img_idx:04d}.png"
                plt.imsave(save_path, img.permute(1, 2, 0).numpy())
                
            print(f"Generated batch {i+1}/{total_batches}")
    
    # Combine all samples and create a grid
    all_samples = torch.cat(all_samples, dim=0)
    grid = plot_samples(all_samples[:args.num_samples])
    plt.imsave(output_dir / "sample_grid.png", grid)
    
    print(f"Done! Generated {args.num_samples} samples in {output_dir}")

if __name__ == '__main__':
    main()