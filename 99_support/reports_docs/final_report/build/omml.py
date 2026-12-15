# -*- coding: utf-8 -*-
"""LaTeX -> OMML (Office Math) so that equations are native, editable Word
objects instead of embedded pictures."""
import os
import latex2mathml.converter as _conv
from lxml import etree

MML = "http://www.w3.org/1998/Math/MathML"
XSL_CANDIDATES = [
    r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL",
    r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL",
    r"C:\Program Files\Microsoft Office\Office16\MML2OMML.XSL",
    r"C:\Program Files (x86)\Microsoft Office\Office15\MML2OMML.XSL",
]

# latex2mathml emits <mspace width="..."> which the Office stylesheet drops;
# map the common widths onto real space characters so the spacing survives.
_SPACE = {"0.167em": "\u2009", "0.278em": "\u2005", "0.5em": "\u2004",
          "1em": "\u2003", "2em": "\u2003\u2003"}

_TF = None


def _transform():
    global _TF
    if _TF is None:
        for p in XSL_CANDIDATES:
            if os.path.exists(p):
                _TF = etree.XSLT(etree.parse(p))
                break
        else:
            raise FileNotFoundError(
                "MML2OMML.XSL not found; Microsoft Office is required to "
                "emit native equations.")
    return _TF


def _restore_spaces(root):
    for ms in list(root.iter("{%s}mspace" % MML)):
        txt = _SPACE.get(ms.get("width", ""))
        if txt is None:
            try:
                txt = "\u2009" * max(1, int(round(float(
                    ms.get("width", "0.167em").replace("em", "")) / 0.278)))
            except ValueError:
                txt = "\u2009"
        nt = etree.SubElement(ms.getparent(), "{%s}mtext" % MML)
        nt.text = txt
        nt.tail = ms.tail
        ms.getparent().replace(ms, nt)


def latex_to_omml(tex):
    """Return an <m:oMath> lxml element for the given LaTeX snippet."""
    root = etree.fromstring(_conv.convert(tex).encode("utf-8"))
    _restore_spaces(root)
    om = _transform()(root).getroot()
    etree.cleanup_namespaces(om)
    return om
