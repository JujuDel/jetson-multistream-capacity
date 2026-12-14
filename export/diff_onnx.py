"""Structural diff of two ONNX files: nodes, initializers (bitwise), IO, value_info, opset, metadata."""

import sys

import numpy as np
import onnx
from onnx import numpy_helper

a, b = (onnx.load(p) for p in sys.argv[1:3])
ga, gb = a.graph, b.graph
print("opset", [(o.domain, o.version) for o in a.opset_import], [(o.domain, o.version) for o in b.opset_import])
print("nodes equal:", [n.SerializeToString() for n in ga.node] == [n.SerializeToString() for n in gb.node],
      len(ga.node), len(gb.node))
ia = {i.name: numpy_helper.to_array(i) for i in ga.initializer}
ib = {i.name: numpy_helper.to_array(i) for i in gb.initializer}
print("initializers same names:", ia.keys() == ib.keys(), len(ia), len(ib))
print("initializers bitwise equal:", all(np.array_equal(ia[k], ib[k]) for k in ia if k in ib))
print("inputs equal:", [x.SerializeToString() for x in ga.input] == [x.SerializeToString() for x in gb.input])
print("outputs equal:", [x.SerializeToString() for x in ga.output] == [x.SerializeToString() for x in gb.output])
print("value_info:", len(ga.value_info), len(gb.value_info))
print("metadata:", [(p.key) for p in a.metadata_props], [(p.key) for p in b.metadata_props])
print("ir_version:", a.ir_version, b.ir_version, "producer:", a.producer_name, b.producer_name)
