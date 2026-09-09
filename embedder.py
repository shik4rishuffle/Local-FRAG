"""The local embedding model, with a cap on how much CPU it may take.

Chroma's default embedder is all-MiniLM-L6-v2 running under ONNX Runtime, which
sizes its own thread pool to the machine and will happily saturate every core -
indexing a decent-sized vault pins the whole laptop. ONNX Runtime takes a thread
count, but Chroma builds the inference session itself and doesn't expose the
knob, so the only way in is to subclass the embedder and rebuild the session.
"""

import os
from functools import cached_property

import onnxruntime as ort
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

from config import EMBED_THREADS


class CappedONNXMiniLM_L6_V2(ONNXMiniLM_L6_V2):
    """The stock Chroma embedder, held to a fixed number of threads."""

    def __init__(self, threads):
        super().__init__()
        self.threads = threads

    @staticmethod
    def name():
        """Report as the default embedder, because that's exactly what this is.

        Chroma records which embedder built a collection and refuses to open it
        with a different one. The model, the weights and the output vectors are
        all identical here - only the thread count changes - so an index built
        before this class existed stays valid, and one built with it can still be
        read by anything using the stock embedder.
        """
        return "default"

    @cached_property
    def model(self):
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        return ort.InferenceSession(
            os.path.join(self.DOWNLOAD_PATH, self.EXTRACTED_FOLDER_NAME, "model.onnx"),
            # CoreML is available on Apple silicon but Chroma's own comment says
            # it's slower than CPU for this model, so don't offer it the choice.
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )


def embedder():
    """The embedding function to hand to every collection, indexing or querying."""
    return CappedONNXMiniLM_L6_V2(EMBED_THREADS)
