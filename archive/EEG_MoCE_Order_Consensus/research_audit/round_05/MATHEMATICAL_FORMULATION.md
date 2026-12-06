# A curvature-sensitive residual on the second fusion block

Let Xᵢ be the three layer inputs, Yᵢ the untouched B0 attention reads before the second layer norm, r the common Lorentz radius, and o its origin. Both layers retain their original parameters. The second block alone admits the residual because input and output spatial widths both equal 64. Identify Tₒ with its orthonormal 64 spatial coordinates. For each peer j≠i compute

- eᵢⱼ = Logₒ Xⱼ − Logₒ Xᵢ in the origin frame.
- hᵢⱼ = PT from Xᵢ to o of Log at Xᵢ of Xⱼ, expressed in the same frame.
- tᵢ = Logₒ Xᵢ − Logₒ Yᵢ (a tether to the incoming modality).

All cost equations below are coordinatewise. Set E=(e/r)², H=(h/r)² and D=((h−e)/r)². R0 assigns equal peer weights. R1 uses cost E, R2 uses H and R3 uses C=E+(1+E/(1+E))D. Use αᵢⱼ = softmax over peers of −log(1+Cᵢⱼ), replacing C by the arm's cost. R2 uses intrinsic query-centered displacement to score peers; the frame and read still use a chosen origin. R3 compares two geometric measurements of a *single* relationship before normalization. In the flat or common radial case h=e, R3 reduces to R1. The E-dependent coefficient modulates curvature discrepancy separately for each peer and feature. A generic nonlinear flat-space scorer might reproduce its effect.

The common vector vᵢ = tanh(s) ⊙ (tᵢ + Σⱼ αᵢⱼ ⊙ eᵢⱼ) has one learned scale per feature initialized to zero. Bound its length by using uᵢ=vᵢ/sqrt(1+16||vᵢ||²/r²). Return Exp at Yᵢ of PT from o to Yᵢ of uᵢ. The displacement is less than r/4. At zero scale, the implemented update evaluates Yᵢ + 0 exactly while passing a derivative to s. This preserves the original block output and downstream logits even if the proposed branch initially supplies poor cues. The scale can attenuate or reverse a feature update. A nonzero correction can still discard useful signal. The tether targets the last layer's input modality, which already contains cross-modal information.

For positive-sheet x,y set a=−〈x,y〉L/r²−1. Logₓ y = acosh(1+a)/sqrt(a(2+a)) × (y−(1+a)x). The implementation uses the squared chord for a, the series 1−a/3+2a²/15 near coincidence, and the analytic sinh(z)/z limit in Exp. After PT to o the spatial tangent equals v_spatial − v_time x_spatial/(r+x_time). Transport is an isometry. The final feature update occurs in a tangent space and is exponentiated onto the manifold. No direct unnormalized addition of manifold points is used. The coordinatewise weights depend on the learned encoder basis and origin, so a claim of full Lorentz equivariance would be incorrect. [Implementation](residual.py)
