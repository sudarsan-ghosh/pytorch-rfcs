# [RFC-00xx] Add `torch.nn.DynamicTanh` (DyT) to PyTorch

**Authors:** 
* @sudarsan-ghosh (Sudarsan Ghosh, SONY)
* @rohit-kumar-manav (Rohit Kumar Manav, SONY)
## Overview
**What’s being proposed**  
Introduce `DynamicTanh` (DyT) (https://arxiv.org/pdf/2503.10622), a new activation module in `torch.nn` as a drop-in replacement for normalization layers (LayerNorm, RMSNorm) in Transformer-style architectures.

**Why**  
DyT is inspired by the finding that layer normalization in Transformers behaves similarly to a scaled tanh, featuring S‑shaped mappings. Injecting `tanh(α·x)` with learnable parameters often matches or surpasses the performance of standard models—with simpler, more efficient operations.

## Summary

`DynamicTanh` offers a compelling alternative to normalization in Transformers:

- **Simpler & faster**: eliminates stat ops, uses lightweight element-wise math  
- **Effective**: matches or exceeds performance across tasks  
- **Minimal overhead**: easy to use and integrate

By merging DyT into PyTorch core, we empower users to build normalization-free, efficient models with minimal friction.

---

## Motivation

### Use Cases
- Seamlessly replace `LayerNorm` or `RMSNorm` in Transformer blocks (e.g., ViT, LLaMA, wav2vec)
- Enable normalization-free training in vision, language, audio, and other domains

### User Impact
- **Efficiency gains**: Eliminates costly reduction ops (mean/std), simplifying execution  
- **Performance retention**: Models with DyT match or outperform performance across benchmarks  
- **Ease of use**: Drop‑in replacement without special tuning for most scenarios

---

## Metrics

Empirical results from Zhu et al. (2025) demonstrate that DyT achieves comparable or superior performance to LayerNorm (LN) and RMSNorm across diverse tasks, including supervised and self-supervised learning in vision, diffusion models, large language models (LLMs), speech, and DNA sequence modeling. No hyperparameter tuning was required for most experiments, highlighting DyT's simplicity.

### Supervised Learning in Vision
DyT slightly outperforms LN on ImageNet-1K classification for Vision Transformers (ViT) and ConvNeXt models.

| Model       | LN    | DyT   | Change  |
|-------------|-------|-------|---------|
| ViT-B      | 82.3% | 82.5% | ↑0.2%  |
| ViT-L      | 83.1% | 83.6% | ↑0.5%  |
| ConvNeXt-B | 83.7% | 83.7% | -      |
| ConvNeXt-L | 84.3% | 84.4% | ↑0.1%  |

Training loss curves for ViT-B and ConvNeXt-B show similar convergence patterns between DyT and LN.

### Self-Supervised Learning in Vision
DyT performs on par with LN for masked autoencoders (MAE) and DINO on ImageNet-1K (fine-tuned accuracies).

| Model              | LN    | DyT   | Change  |
|--------------------|-------|-------|---------|
| MAE ViT-B         | 83.2% | 83.2% | -      |
| MAE ViT-L         | 85.5% | 85.4% | ↓0.1%  |
| DINO ViT-B (patch 16) | 83.2% | 83.4% | ↑0.2%  |
| DINO ViT-B (patch 8)  | 84.1% | 84.5% | ↑0.4%  |

### Diffusion Models
DyT achieves comparable or better FID scores (lower is better) for Diffusion Transformers (DiT) on ImageNet generation.

| Model  | LN   | DyT  | Change |
|--------|------|------|--------|
| DiT-B | 64.9 | 63.9 | ↓1.0  |
| DiT-L | 45.9 | 45.7 | ↓0.2  |
| DiT-XL| 19.9 | 20.8 | ↑0.9  |

### Large Language Models
DyT matches RMSNorm for LLaMA models pretrained on The Pile (200B tokens), evaluated on training loss and average zero-shot performance (15 lm-eval tasks).

| Model     | RMSNorm (Score / Loss) | DyT (Score / Loss) | Change    |
|-----------|------------------------|--------------------|-----------|
| LLaMA 7B | 0.513 / 1.59          | 0.513 / 1.60      | - / ↑0.01|
| LLaMA 13B| 0.529 / 1.53          | 0.529 / 1.54      | - / ↑0.01|
| LLaMA 34B| 0.536 / 1.50          | 0.536 / 1.50      | - / -    |
| LLaMA 70B| 0.549 / 1.45          | 0.549 / 1.45      | - / -    |

Pretraining loss curves are closely aligned across model sizes.

### Self-Supervised Learning in Speech
DyT performs comparably to LN for wav2vec 2.0 on LibriSpeech (validation loss).

| Model            | LN   | DyT  | Change |
|------------------|------|------|--------|
| wav2vec 2.0 Base| 1.95| 1.95| -     |
| wav2vec 2.0 Large| 1.92| 1.91| ↓0.01 |

### DNA Sequence Modeling
DyT maintains performance parity with LN on GenomicBenchmarks classification (averaged accuracy).

| Model          | LN    | DyT   | Change |
|----------------|-------|-------|--------|
| HyenaDNA      | 85.2% | 85.2% | -      |
| Caduceus      | 86.9% | 86.9% | -      |

Additional analyses show DyT's α correlates with 1/std of activations, and optimal α initialization varies by model size (e.g., smaller for larger LLMs).

For full details, see Zhu et al. (2025).

To measure the value post-merge, we will track:
- Adoption in PyTorch-based models (e.g., integration in torchvision or torchaudio examples).
- Performance improvements in user-reported benchmarks (e.g., latency reductions in LLMs via GitHub issues).
- Community feedback through tracking issues, aiming for <5% regression reports in stability metrics.

---

## Prior Art

DyT builds on observations that LayerNorm (Ba et al., 2016) introduces tanh-like non-linearities, as analyzed in the paper (Section 3) and recent works like Ni et al. (2024). It has been inspired by normalization-free techniques such as Fixup (Zhang et al., 2019) and SkipInit (De and Smith, 2020), which the paper ablates against (Table 9), showing DyT's superior performance.

In PyTorch, similar features exist in `LayerNorm` and ongoing discussions for RMSNorm (e.g., GitHub issue #128713 and PR #105077), but DyT avoids reductions for efficiency. Community experiments (e.g., Hugging Face Transformers' RMSNorm addition in PR #14800) highlight stability gains in LLMs, but still rely on statistics computation, which DyT eliminates.

Related papers include the original LayerNorm (Ba et al., 2016) and RMSNorm (Zhang and Sennrich, 2019). Online discussions (e.g., Medium articles on "Transformers Without Normalization" and arXiv citations in works like "DNT: A Deeply Normalized Transformer" [arXiv:2507.17501]) emphasize DyT's potential for bio-modeling (e.g., DNA tasks in Table 6) and compact spaces, with lessons from norm variants' adoption: simplicity drives usage.

No direct equivalents exist in PyTorch core, making DyT a novel addition.

---

## How We Teach This

Introduce DyT as a "lightweight normalization replacement" in the `torch.nn` documentation, emphasizing its element-wise tanh-based scaling that mimics LayerNorm's S-shaped behavior (paper Figure 2). Key terminology: "Dynamic" refers to the learnable α scalar that adapts to activation scales (paper Section 4).

Reorganize the nn.normalization docs to include DyT alongside LayerNorm and GroupNorm, with a comparison table highlighting efficiency (no reductions) and use cases (Transformers).

For users, add a beginner tutorial in pytorch/tutorials: "Building Normalization-Free Transformers," demonstrating swaps in ViT and LLaMA models, including α tuning tips (e.g., 0.5 default, but 0.2 for large LLMs per Table 10). Provide code snippets and a notebook showing loss curves (Figure 5-6) for hands-on learning.

---

## Drawbacks / Alternatives

| Approach        | Pros                                     | Cons                                                                 |
|----------------|------------------------------------------|----------------------------------------------------------------------|
| **LayerNorm**   | Robust, well‑validated                   | Expensive reduction ops, memory & compute intensive                 |
| **RMSNorm**     | Slightly cheaper than LN                 | Still requires normalization steps                                  |
| **DynamicTanh** | Efficient, simpler, performance‑preserving | Potential gradient saturation; tuning α‑init may be required        |

**Considerations:**
- `tanh` may saturate gradients; α needs careful initialization (default = 0.5, but possibly 0.2 for large LLMs)  
- May not generalize to CNNs (e.g., replacing BatchNorm) without further research (paper Appendix D, Table 16)

**Backward Compatibility:** No breaking changes; DyT is an additive module and can replace LayerNorm via configuration swaps in existing models without affecting pretrained weights.

---

## Proposed Implementation

### API Signature
```python
class DynamicTanh(Module):
    r"""Applies the Dynamic Tanh (DyT) transformation element-wise over a mini-batch of inputs.

    This layer implements the operation as described in
    the paper `Transformers without Normalization <https://arxiv.org/pdf/2503.10622>`__
    
    The operation is defined as:

    .. math::
        \text{DyT}(x) = \gamma \cdot \tanh(\alpha \cdot x) + \beta

    where :math:`\alpha` is a learnable scalar, and :math:`\gamma` and :math:`\beta` are learnable
    per-element parameters when :attr:`elementwise_affine` is ``True``. The transformation is
    applied over the last :math:`D` dimensions of the input, where :math:`D` is the length of
    :attr:`normalized_shape`.

    Unlike traditional normalization layers, DyT does not compute statistics (e.g., mean or variance)
    rather applies an element-wise tanh activation scaled by a learnable scalar :math:`\alpha`,
    followed by an optional per-element affine transformation.

    Args:
        normalized_shape (int or list or torch.Size): Input shape to apply the transformation,
            expected to match the last dimensions of the input tensor. For example, if
            :attr:`normalized_shape` is ``(C,)`` for a tensor of shape ``(N, T, C)``, the
            transformation is applied over the last dimension.
        alpha_init_value (float, optional): Initial value for the learnable scalar :math:`\alpha`.
            Must be positive. Default: 0.5.
        eps (float, optional): A small value added to :math:`\alpha` for numerical stability.
            Default: 1e-5.
        elementwise_affine (bool, optional): If ``True``, this module has learnable per-element
            affine parameters :math:`\gamma` and :math:`\beta`. Default: ``True``.
        bias (bool, optional): If ``True`` and :attr:`elementwise_affine` is ``True``, includes
            a learnable bias :math:`\beta`. Default: ``True``.
        device (torch.device, optional): Device for the parameters. Default: None.
        dtype (torch.dtype, optional): Data type for the parameters. Default: None.

    Attributes:
        normalized_shape (tuple): Shape over which the transformation is applied.
        alpha (torch.Tensor): Learnable scalar parameter :math:`\alpha`.
        weight (torch.Tensor): Learnable per-element weight :math:`\gamma` (if :attr:`elementwise_affine` is ``True``).
        bias (torch.Tensor): Learnable per-element bias :math:`\beta` (if :attr:`elementwise_affine` and :attr:`bias` are ``True``).

    Shape:
        - Input: :math:`(*, S_1, ..., S_n)` where :math:`(S_1, ..., S_n)` matches :attr:`normalized_shape`.
        - Output: Same shape as input.

    Examples:
        >>> # NLP Example
        >>> batch, sentence_length, embedding_dim = 20, 5, 10
        >>> input = torch.randn(batch, sentence_length, embedding_dim)
        >>> dyt = nn.DynamicTanh(embedding_dim)
        >>> output = dyt(input)
        >>>
        >>> # Image Example
        >>> N, C, H, W = 20, 5, 10, 10
        >>> input = torch.randn(N, C, H, W)
        >>> dyt = nn.DynamicTanh([C, H, W])
        >>> output = dyt(input)

    Reference:
        Zhu et al., "Transformers without Normalization," arXiv:2503.10622v2, 2025.
    """

    __constants__ = ["normalized_shape", "eps", "alpha_init_value", "elementwise_affine", "bias"]
    normalized_shape: Tuple[int, ...]
    eps: float
    alpha_init_value: float
    elementwise_affine: bool
    bias: bool

    def __init__(
        self,
        normalized_shape: Union[int, Tuple[int, ...]],
        alpha_init_value: float = 0.5,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        
        # Validate normalized_shape like LayerNorm does
        if len(self.normalized_shape) == 0:
            raise RuntimeError("Expected normalized_shape to be at least 1-dimensional, i.e., containing at least one element, but got normalized_shape = []")
            
        if alpha_init_value <= 0:
            raise ValueError("alpha_init_value must be positive")
        self.alpha_init_value = alpha_init_value
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        self.alpha = Parameter(torch.tensor(alpha_init_value, **factory_kwargs))
        if self.elementwise_affine:
            self.weight = Parameter(torch.empty(self.normalized_shape, **factory_kwargs))
            if bias:
                self.bias = Parameter(torch.empty(self.normalized_shape, **factory_kwargs))
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize parameters: alpha to alpha_init_value, weight to ones, bias to zeros."""
        if self.elementwise_affine:
            torch.nn.init.ones_(self.weight)
            if self.bias is not None:
                torch.nn.init.zeros_(self.bias)
        torch.nn.init.constant_(self.alpha, self.alpha_init_value)

    def forward(self, input: Tensor) -> Tensor:
        """Apply DyT transformation: tanh(alpha * x) * weight + bias."""
        if input.shape[-len(self.normalized_shape):] != self.normalized_shape:
            # Match LayerNorm's error message format
            normalized_shape_str = list(self.normalized_shape)
            raise RuntimeError(f"Given normalized_shape={normalized_shape_str}, expected input with shape [*, {', '.join(map(str, self.normalized_shape))}], but got input of size{list(input.shape)}")
        output = torch.tanh(self.alpha.clamp(min=self.eps) * input)
        if self.elementwise_affine:
            output = output * self.weight
            if self.bias is not None:
                output = output + self.bias
        return output

    def extra_repr(self) -> str:
        return (
            f"normalized_shape={self.normalized_shape}, eps={self.eps}, "
            f"alpha_init_value={self.alpha_init_value}, "
            f"elementwise_affine={self.elementwise_affine}, bias={self.bias}"
        )
```

- Designed as a direct replacement for normalization layers  
- `tanh(α·x)` mimics normalization behavior (scale + squash)

### Module Naming & Placement
- Add as `torch.nn.DynamicTanh` with alias `torch.nn.DyT`
- Define in `torch/nn/modules/normalization.py` (near `LayerNorm`, `RMSNorm`, etc.)
- Update `__init__.py`, docs, and example catalogs to showcase DyT’s usage

### Dependencies & Kernel Strategy
- Initially rely on existing `torch.tanh` (handles CPU/CUDA)
- Later consider fused kernel in `aten` for enhanced throughput

### Tests
- Unit tests: input/output shapes, `gradcheck`, device equivalence
- Performance benchmarks vs `LayerNorm`/`RMSNorm` (latency, memory, throughput)

### Documentation
- Add docstring, formula, and example
- Update API docs
- Provide a tutorial demonstrating replacing `LayerNorm` with `DynamicTanh` in Transformer models

### Corner Cases
- Negative/zero α: Clamped by eps to prevent instability.
- Shape mismatches: Raise errors formatted like LayerNorm.
- No affine params: Skip weight/bias for lightweight use.

### Interactions
- With `torch.compile`: Potential for fusion of tanh and affine ops.
- With `autograd`: Gradients flow through tanh; tested for saturation risks (paper Section 6.1).
- Mixed precision: Stable in BF16/FP16, as element-wise ops are efficient.

### Example: Swapping in a Transformer Block
```python
# Original with LayerNorm
block = nn.Sequential(
    nn.LayerNorm(embedding_dim),
    nn.Linear(embedding_dim, embedding_dim),
)

# With DyT
block = nn.Sequential(
    nn.DynamicTanh(embedding_dim),
    nn.Linear(embedding_dim, embedding_dim),
)
```

[Placeholder for Diagram: S-shaped tanh curve vs. LayerNorm mapping (as in paper Figure 2)]

---

## Unresolved Questions

- File placement: Confirmed as normalization.py for norm replacement, but should we consider activation.py if viewed as an activation?
- α initialization: Default 0.5 works for most (paper Section 7), but LLMs may need model-specific presets (e.g., 0.2/0.05 per Table 10)—add as optional arg?
- Fused kernels: Scope and priority for aten integration to boost throughput (paper Appendix C notes ~8% unoptimized speedup)?
- Scope: Out-of-scope: Full BatchNorm replacement in CNNs (paper Appendix D, Table 16 shows limitations); focus on Transformers.

---

## Resolution
[To be determined after discussion.]

### Level of Support
[Positive feedback.]

## Next Steps
- Open tracking issue for implementation.
- Prototype PR with tests/benchmarks.

---

## References
- Zhu, J., Chen, X., He, K., LeCun, Y., & Liu, Z. (2025). "Transformers without Normalization." arXiv:2503.10622v2.
- Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). "Layer Normalization." arXiv:1607.06450.
- Zhang, R., & Sennrich, R. (2019). "Root Mean Square Layer Normalization." arXiv:1910.07467.
- Zhang, H., Dauphin, Y. N., & Ma, T. (2019). "Fixup Initialization: Residual Learning Without Normalization." arXiv:1901.09321.
- De, S., & Smith, S. L. (2020). "Batch Normalization Biases Residual Blocks Towards the Identity Function in Deep Networks." arXiv:2002.10444.
- Ni, R., et al. (2024). "The Non-Linearity of Layer Normalization." [Relevant citation from paper].
- Additional: Discussions in Hugging Face Transformers PR #14800 and PyTorch issue #128713.