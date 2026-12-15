# -*- coding: utf-8 -*-
"""LaTeX source of the numbered equations in the report."""

EQ_TEX = {
    "eq_forward":
        r"\Delta\hat{F}_{\mathrm{rel}}(t)=\alpha_{\mathrm{eff}}"
        r"\frac{A(t)}{A_{\odot}}\,\Phi(\mu(t))",
    "eq_mu":
        r"\mu=\sin\lambda\,\sin B_0+\cos\lambda\,\cos B_0"
        r"\,\cos(\varphi-L_0)",
    "eq_phi":
        r"\Phi(\mu)=1-(1-\mu)^{1.9152}",
    "eq_down":
        r"I_{\mathrm{out}}=\frac{\mathrm{resize}(I\odot w)}"
        r"{\mathrm{resize}(w)},\quad w_i=\left[\,I_i\ \text{finite}\,\right]",
    "eq_delta":
        r"\Delta I=I-I_0,\quad I_0=\mathrm{median}(I_{\mathrm{disk}})",
    "eq_loss":
        r"\mathcal{L}=w_d\,\mathcal{L}_{\mathrm{data}}"
        r"+w_p\,\mathcal{L}_{\mathrm{phys}}+w_r\,\mathcal{L}_{\mathrm{reg}}",
    "eq_iou":
        r"\mathrm{IoU}=\frac{\left|P\cap G\right|}{\left|P\cup G\right|}",
    "eq_psnr":
        r"\mathrm{PSNR}=10\log_{10}\frac{\mathrm{MAX}^2}{\mathrm{MSE}}",
}
