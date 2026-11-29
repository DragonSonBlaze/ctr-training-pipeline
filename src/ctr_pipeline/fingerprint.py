"""Content fingerprint of one day's training set, computed from the Parquet files on disk.

Each row is hashed on its own and the row hashes are summed modulo 2**64. A sum does not
depend on row order or on how Spark split the rows across part files, so the same rows always
give the same fingerprint. A changed value changes one row hash, and so the total. Batches
keep memory bounded to one batch of rows.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from ctr_pipeline.errors import MissingInputError

logger = logging.getLogger(__name__)

UINT64_MODULUS = 2**64
# This runs in the same process as the Spark driver, so the batches stay small to leave
# memory for the JVM when the fingerprint follows the Parquet write.
DEFAULT_BATCH_ROWS = 100_000


def day_fingerprint(folder: Path, batch_rows: int = DEFAULT_BATCH_ROWS) -> str:
    """Fingerprint of every row in a day folder, e.g. "rowhash-sum:<total>:<rows>"."""
    if not folder.is_dir():
        raise MissingInputError(f"training set folder is missing: {folder}")
    dataset = ds.dataset(folder)
    # Sorted names give one column order whatever order the files were written in.
    columns = sorted(dataset.schema.names)
    # One pandas dtype per Arrow type, fixed by the schema, so a batch with a null in a
    # column is not converted differently from a batch without one.
    dtypes = _nullable_dtypes(dataset.schema)
    total = 0
    rows = 0
    for batch in dataset.to_batches(columns=columns, batch_size=batch_rows):
        if batch.num_rows == 0:
            continue
        frame = batch.to_pandas(types_mapper=dtypes.get)
        total = (total + _batch_hash_sum(frame)) % UINT64_MODULUS
        rows += batch.num_rows
    if rows == 0:
        raise MissingInputError(f"training set folder has no rows: {folder}")
    logger.debug("fingerprinted %d rows in %s", rows, folder)
    return f"rowhash-sum:{total}:{rows}"


def _nullable_dtypes(schema: pa.Schema) -> dict[pa.DataType, pd.api.extensions.ExtensionDtype]:
    """The nullable pandas dtype for each Arrow type in the schema. Other types keep the default."""
    dtypes: dict[pa.DataType, pd.api.extensions.ExtensionDtype] = {}
    for field in schema:
        dtype = _nullable_dtype(field.type)
        if dtype is not None:
            dtypes[field.type] = dtype
    return dtypes


def _nullable_dtype(arrow_type: pa.DataType) -> pd.api.extensions.ExtensionDtype | None:
    if pa.types.is_integer(arrow_type):
        return pd.Int64Dtype()
    if pa.types.is_floating(arrow_type):
        return pd.Float64Dtype()
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return pd.StringDtype()
    if pa.types.is_boolean(arrow_type):
        return pd.BooleanDtype()
    return None


def _batch_hash_sum(frame: pd.DataFrame) -> int:
    """Sum of the per-row hashes in one batch, as an integer that wraps at 2**64."""
    row_hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
    return int(row_hashes.sum(dtype=np.uint64))
