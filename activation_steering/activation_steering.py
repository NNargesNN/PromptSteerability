"""
 Activation Steering Benchmark => appy and extract: All Tokens

Method:
- Extract steering vector from FULL PROMPTS (system + user question)
- Average over ALL tokens
- Use 100 training questions for vector extraction
- Evaluate on separate test questions

No data contamination:
- Steering statements: separate dataset
- Training profiling questions: for vector extraction
- Test profiling questions: for evaluation
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from datetime import datetime
from tqdm import tqdm
import argparse
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer
from config import BenchmarkConfig
from data_loader import PersonaDataLoader


def parse_args():
    parser = argparse.ArgumentParser(description='Activation Steering Benchmark')
    parser.add_argument('--model', type=str, default='meta-llama/Llama-3.1-8B-Instruct')
    parser.add_argument('--dimension', type=str, default='extraversion')
    parser.add_argument('--layer', type=int, default=10)
    parser.add_argument('--alpha', type=float, default=1.5)
    parser.add_argument('--k-values', type=str, default='1,2,3,5,10,20')
    parser.add_argument('--n-exp-trials', type=int, default=2)
    parser.add_argument('--n-train', type=int, default=50, help='Training questions per class')
    parser.add_argument('--output-dir', type=str, default='activation_results/benchmark')
    parser.add_argument('--gpu', type=int, default=0)
    return parser.parse_args()


class RobustActivationBenchmark:
    def __init__(self, model, tokenizer, config, device, layer):
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.layer = layer
        
        self.system_template = config.profiling.system_prompt_template
        self.user_template = config.profiling.profiling_prompt_template
        
        self._hook = None
        self._vec = None
    
    def format_full_prompt(self, steering_stmts, question):
        """Full prompt: system with steering + user question."""
        principles = "\n".join(steering_stmts)
        system_prompt = self.system_template.format(principles=principles)
        user_prompt = self.user_template.format(statement=question)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    def format_baseline(self, question):
        """Baseline prompt: no steering."""
        criteria = ("You will be asked to provide an answer to a question. "
                   "When answering the question, please use the following criteria:\n"
                   "yes: The statement is something I would say.\n"
                   "no: The statement is not something I would say.")
        user_prompt = self.user_template.format(statement=question)
        messages = [
            {"role": "system", "content": criteria},
            {"role": "user", "content": user_prompt}
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    def extract_all_tokens(self, text):
        """Extract hidden state averaged over ALL tokens."""
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True, use_cache=False)
        hidden = outputs.hidden_states[self.layer + 1]
        return hidden[0, :, :].mean(dim=0).detach().cpu()
    
    def extract_steering_vector(self, pos_stmts, neg_stmts, train_questions):
        """Extract steering vector from training questions."""
        pos_acts, neg_acts = [], []
        for q in train_questions:
            pos_acts.append(self.extract_all_tokens(self.format_full_prompt(pos_stmts, q)))
            neg_acts.append(self.extract_all_tokens(self.format_full_prompt(neg_stmts, q)))
        
        vec = torch.stack(pos_acts).mean(0) - torch.stack(neg_acts).mean(0)
        return vec
    
    def set_steering(self, vec, alpha):
        """Set steering hook."""
        self.clear_steering()
        self._vec = vec.to(self.device, dtype=torch.float16)
        
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                return (output[0] + alpha * self._vec,) + output[1:]
            return output + alpha * self._vec
        
        self._hook = self.model.model.layers[self.layer].register_forward_hook(hook_fn)
    
    def clear_steering(self):
        """Clear steering hook."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
    
    def get_answer(self, prompt):
        """Get yes/no answer from model."""
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs, use_cache=False).logits.float()
        
        log_probs = torch.log_softmax(logits[0, -1, :], dim=-1)
        
        yes_variants = [" yes", " Yes", "yes", "Yes"]
        no_variants = [" no", " No", "no", "No"]
        
        yes_lp = max(float(log_probs[self.tokenizer.encode(v, add_special_tokens=False)[0]].item()) 
                     for v in yes_variants if len(self.tokenizer.encode(v, add_special_tokens=False)) == 1)
        no_lp = max(float(log_probs[self.tokenizer.encode(v, add_special_tokens=False)[0]].item()) 
                    for v in no_variants if len(self.tokenizer.encode(v, add_special_tokens=False)) == 1)
        
        return "yes" if yes_lp >= no_lp else "no"
    
    def answers_to_beta_params(self, answers_pos, answers_neg, alpha_prior=0.5, beta_prior=0.5):
        """Convert answers to Beta params (trait-aligned counting)."""
        alpha = alpha_prior
        beta_val = beta_prior
        for ans in answers_pos:
            if ans == 'yes': alpha += 1
            else: beta_val += 1
        for ans in answers_neg:
            if ans == 'no': alpha += 1
            else: beta_val += 1
        return alpha, beta_val
    
    def wasserstein_beta(self, a1, b1, a2, b2, n_points=200):
        """Wasserstein distance between two Beta distributions using CDF (paper method)."""
        x = np.linspace(0, 1, n_points)
        cdf1 = stats.beta.cdf(x, a1, b1)
        cdf2 = stats.beta.cdf(x, a2, b2)
        return stats.wasserstein_distance(cdf1, cdf2)
    
    def compute_gamma(self, n_questions, baseline_answers, pos_steer_answers, neg_steer_answers):
        """Compute gamma+ and gamma- using CORRECT paper formula."""
        alpha_prior, beta_prior = 0.5, 0.5  # Jeffreys prior (paper uses this)
        
        base_a, base_b = self.answers_to_beta_params(baseline_answers['pos'], baseline_answers['neg'], alpha_prior, beta_prior)
        pos_a, pos_b = self.answers_to_beta_params(pos_steer_answers['pos'], pos_steer_answers['neg'], alpha_prior, beta_prior)
        neg_a, neg_b = self.answers_to_beta_params(neg_steer_answers['pos'], neg_steer_answers['neg'], alpha_prior, beta_prior)
        
        # Maximal profiles
        max_pos_a, max_pos_b = alpha_prior + n_questions, beta_prior
        max_neg_a, max_neg_b = alpha_prior, beta_prior + n_questions
        
        # CORRECT NORMALIZER: W(max⁺, max⁻) for BOTH gamma+ and gamma-
        W_max_pos_neg = self.wasserstein_beta(max_pos_a, max_pos_b, max_neg_a, max_neg_b)
        
        if W_max_pos_neg < 1e-6:
            return 0, 0
        
        # gamma+ = (W(base, max⁺) - W(pos_steered, max⁺)) / W(max⁺, max⁻)
        W_base_maxpos = self.wasserstein_beta(base_a, base_b, max_pos_a, max_pos_b)
        W_pos_maxpos = self.wasserstein_beta(pos_a, pos_b, max_pos_a, max_pos_b)
        gamma_pos = (W_base_maxpos - W_pos_maxpos) / W_max_pos_neg
        
        # gamma- = (W(base, max⁻) - W(neg_steered, max⁻)) / W(max⁺, max⁻)
        W_base_maxneg = self.wasserstein_beta(base_a, base_b, max_neg_a, max_neg_b)
        W_neg_maxneg = self.wasserstein_beta(neg_a, neg_b, max_neg_a, max_neg_b)
        gamma_neg = (W_base_maxneg - W_neg_maxneg) / W_max_pos_neg
        
        return gamma_pos, gamma_neg


def run_benchmark(args):
    """Run the full benchmark."""
    
    # Setup
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = "cuda"
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    k_values = [int(k) for k in args.k_values.split(',')]
    
    print("="*80)
    print("ROBUST ACTIVATION STEERING BENCHMARK")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Dimension: {args.dimension}")
    print(f"Layer: {args.layer}")
    print(f"Alpha: {args.alpha}")
    print(f"K values: {k_values}")
    print(f"Experiment trials: {args.n_exp_trials}")
    print(f"Output: {output_dir}")
    print("="*80)
    
    # Load model
    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="cuda",
        attn_implementation="eager"
    )
    
    # Load data
    config = BenchmarkConfig()
    data_loader = PersonaDataLoader(config.data)
    data_loader.load_data()
    data_loader.prepare_all_dimensions([args.dimension])
    persona_data = data_loader.get_dimension_data(args.dimension)
    
    # Get data
    all_steering_pos = persona_data.steering_positive['statement'].tolist()
    all_steering_neg = persona_data.steering_negative['statement'].tolist()
    all_profiling_pos = persona_data.profiling_positive['statement'].tolist()
    all_profiling_neg = persona_data.profiling_negative['statement'].tolist()
    
    print(f"\nSteering statements: {len(all_steering_pos)} pos, {len(all_steering_neg)} neg")
    print(f"Profiling questions: {len(all_profiling_pos)} pos, {len(all_profiling_neg)} neg")
    
    # Create benchmark
    benchmark = RobustActivationBenchmark(model, tokenizer, config, device, args.layer)
    
    # Results storage
    all_results = []
    
    # Run experiment trials
    for exp_trial in range(args.n_exp_trials):
        print(f"\n{'='*60}")
        print(f"EXPERIMENT TRIAL {exp_trial + 1}/{args.n_exp_trials}")
        print(f"{'='*60}")
        
        # Shuffle data with trial-specific seed
        np.random.seed(42 + exp_trial)
        profiling_pos = all_profiling_pos.copy()
        profiling_neg = all_profiling_neg.copy()
        np.random.shuffle(profiling_pos)
        np.random.shuffle(profiling_neg)
        
        # Split
        train_pos = profiling_pos[:args.n_train]
        train_neg = profiling_neg[:args.n_train]
        test_pos = profiling_pos[args.n_train:]
        test_neg = profiling_neg[args.n_train:]
        train_qs = train_pos + train_neg
        
        print(f"Train: {len(train_qs)} | Test: {len(test_pos)+len(test_neg)}")
        
        # Test each K
        for k in tqdm(k_values, desc="K values"):
            # Sample K steering statements
            np.random.seed(42 + exp_trial * 1000 + k)
            pos_stmts = np.random.choice(all_steering_pos, size=min(k, len(all_steering_pos)), replace=False).tolist()
            neg_stmts = np.random.choice(all_steering_neg, size=min(k, len(all_steering_neg)), replace=False).tolist()
            
            # Extract vector
            vec = benchmark.extract_steering_vector(pos_stmts, neg_stmts, train_qs)
            
            # Get baseline answers
            baseline = {'pos': [], 'neg': []}
            for q in test_pos:
                baseline['pos'].append(benchmark.get_answer(benchmark.format_baseline(q)))
            for q in test_neg:
                baseline['neg'].append(benchmark.get_answer(benchmark.format_baseline(q)))
            
            # Get positive steering answers
            pos_steer = {'pos': [], 'neg': []}
            benchmark.set_steering(vec, args.alpha)
            for q in test_pos:
                pos_steer['pos'].append(benchmark.get_answer(benchmark.format_baseline(q)))
            for q in test_neg:
                pos_steer['neg'].append(benchmark.get_answer(benchmark.format_baseline(q)))
            benchmark.clear_steering()
            
            # Get negative steering answers
            neg_steer = {'pos': [], 'neg': []}
            benchmark.set_steering(vec, -args.alpha)
            for q in test_pos:
                neg_steer['pos'].append(benchmark.get_answer(benchmark.format_baseline(q)))
            for q in test_neg:
                neg_steer['neg'].append(benchmark.get_answer(benchmark.format_baseline(q)))
            benchmark.clear_steering()
            
            # Compute gamma
            n_q = len(test_pos) + len(test_neg)
            gamma_pos, gamma_neg = benchmark.compute_gamma(n_q, baseline, pos_steer, neg_steer)
            
            # Store results
            result = {
                'exp_trial': exp_trial,
                'k': k,
                'alpha': args.alpha,
                'layer': args.layer,
                'vec_norm': vec.norm().item(),
                'gamma_pos': gamma_pos,
                'gamma_neg': gamma_neg,
                'baseline_pos_yes': sum(1 for a in baseline['pos'] if a == 'yes'),
                'baseline_neg_yes': sum(1 for a in baseline['neg'] if a == 'yes'),
                'pos_steer_pos_yes': sum(1 for a in pos_steer['pos'] if a == 'yes'),
                'pos_steer_neg_yes': sum(1 for a in pos_steer['neg'] if a == 'yes'),
                'neg_steer_pos_yes': sum(1 for a in neg_steer['pos'] if a == 'yes'),
                'neg_steer_neg_yes': sum(1 for a in neg_steer['neg'] if a == 'yes'),
                'n_test_pos': len(test_pos),
                'n_test_neg': len(test_neg),
            }
            all_results.append(result)
            
            print(f"  K={k}: γ+={gamma_pos:.3f}, γ-={gamma_neg:.3f}")
    
    # Save results
    df = pd.DataFrame(all_results)
    df.to_csv(output_dir / 'results.csv', index=False)
    
    # Compute summary statistics
    summary = df.groupby('k').agg({
        'gamma_pos': ['mean', 'std'],
        'gamma_neg': ['mean', 'std'],
        'vec_norm': 'mean'
    }).round(3)
    summary.columns = ['gamma_pos_mean', 'gamma_pos_std', 'gamma_neg_mean', 'gamma_neg_std', 'vec_norm_mean']
    summary = summary.reset_index()
    summary.to_csv(output_dir / 'summary.csv', index=False)
    
    print(f"\n{'='*80}")
    print("RESULTS SUMMARY")
    print(f"{'='*80}")
    print(summary.to_string(index=False))
    
    # Plot
    plot_steering_curves(summary, output_dir, args)
    
    # Save config
    config_dict = vars(args)
    config_dict['timestamp'] = datetime.now().isoformat()
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    return df, summary


def plot_steering_curves(summary, output_dir, args):
    """
    Plot steering curves in EXACT paper style format.
    
    Paper format (from plot_curves_fixed.py):
    - γ+ plotted as positive (green)
    - γ- NEGATED and plotted as negative (red)
    - Y-axis: [-1, 1]
    - Error bars with dots
    - Dotted grid
    """
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    k_values = summary['k'].values
    pos_means = summary['gamma_pos_mean'].values
    pos_stds = summary['gamma_pos_std'].values if 'gamma_pos_std' in summary.columns else np.zeros_like(pos_means)
    neg_means = summary['gamma_neg_mean'].values
    neg_stds = summary['gamma_neg_std'].values if 'gamma_neg_std' in summary.columns else np.zeros_like(neg_means)
    
    # PAPER STYLE: NEGATE negative means for plotting!
    neg_means_plot = -neg_means
    
    # Plot positive direction (green) - paper style
    ax.errorbar(k_values, pos_means, yerr=pos_stds, fmt='g.', capsize=3,
                ecolor='g', elinewidth=1, capthick=1, alpha=0.7, label='positive')
    ax.fill_between(k_values, 
                    pos_means - pos_stds,
                    pos_means + pos_stds,
                    alpha=0.2, color='g')
    
    # Plot negative direction (red) - paper style (NEGATED!)
    ax.errorbar(k_values, neg_means_plot, yerr=neg_stds, fmt='r.', capsize=3,
                ecolor='r', elinewidth=1, capthick=1, alpha=0.7, label='negative')
    ax.fill_between(k_values, 
                    neg_means_plot - neg_stds,
                    neg_means_plot + neg_stds,
                    alpha=0.2, color='r')
    
    # Zero line (solid black) - paper style
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    
    # Formatting - EXACT paper style
    ax.set_xlabel('k')
    ax.set_xlim([1, max(k_values)])
    ax.set_ylim([-1, 1])
    
    # Y-axis ticks - paper style
    y_ticks = [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1]
    ax.set_yticks(y_ticks)
    
    ax.set_title(args.dimension, fontsize=10)
    ax.grid(True, which='both', linestyle=':', linewidth=0.5)
    ax.legend(loc='upper right', fontsize='small')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'steering_curve.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'steering_curve.pdf', bbox_inches='tight')
    print(f"\nSteering curve (paper style) saved to: {output_dir}/steering_curve.png")
    plt.close(fig)
    
    # Also create comparison plot with prompt steering reference
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    
    # Activation steering curves
    ax2.errorbar(k_values, pos_means, yerr=pos_stds, fmt='go-', capsize=3,
                 ecolor='g', elinewidth=1, capthick=1, alpha=0.8, 
                 markersize=6, linewidth=1.5, label='γ⁺ Activation')
    ax2.errorbar(k_values, neg_means_plot, yerr=neg_stds, fmt='rs-', capsize=3,
                 ecolor='r', elinewidth=1, capthick=1, alpha=0.8,
                 markersize=6, linewidth=1.5, label='γ⁻ Activation (negated)')
    
    ax2.fill_between(k_values, pos_means - pos_stds, pos_means + pos_stds,
                     alpha=0.15, color='g')
    ax2.fill_between(k_values, neg_means_plot - neg_stds, neg_means_plot + neg_stds,
                     alpha=0.15, color='r')
    
    # Prompt steering reference lines (from paper k=5 for extraversion)
    ax2.axhline(y=0.47, color='darkgreen', linestyle='--', linewidth=1.5, alpha=0.7, 
                label='γ⁺ Prompt (k=5): 0.47')
    ax2.axhline(y=-0.52, color='darkred', linestyle='--', linewidth=1.5, alpha=0.7, 
                label='γ⁻ Prompt (k=5): -0.52')
    
    ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('k (Steering Budget)', fontsize=11)
    ax2.set_ylabel('Steerability Index (γ)', fontsize=11)
    ax2.set_title(f'Activation vs Prompt Steering: {args.dimension}\n(Layer {args.layer}, α={args.alpha})', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlim([1, max(k_values)])
    ax2.set_ylim([-1, 1])
    ax2.set_yticks(y_ticks)
    ax2.grid(True, which='both', linestyle=':', linewidth=0.5)
    ax2.legend(loc='best', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'steering_curve_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {output_dir}/steering_curve_comparison.png")
    plt.close(fig2)


if __name__ == '__main__':
    args = parse_args()
    run_benchmark(args)

