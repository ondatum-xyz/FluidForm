import numpy as np
import fluidform_core
from fluidform.ir import tape as T

def compile(node):
    tp = T.build(node)
    return fluidform_core.Tape(tp.ops, tp.imms, tp.consts, tp.n_slots, tp.out_slot), tp
