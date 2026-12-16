"""
RFQ module for equity OTC quote solving: one unknown of a position (product, size and cash legs) so that its trade
value hits a target. See ``quantark/rfq/README.md``.
"""

from quantark.rfq.models import (
    RFQEngineSpec,
    RFQInputMode,
    RFQLegValue,
    RFQObjectInput,
    RFQPositionInput,
    RFQQuote,
    RFQQuoteStatus,
    RFQRequest,
    RFQTarget,
    RFQTargetBasis,
    RFQTargetLabel,
    RFQTermsheetInput,
    RFQUnknownSpec,
)
from quantark.rfq.service import RFQService, quote_rfq
from quantark.rfq.catalog import PRODUCT_SPECS, RowError, RowRequest, catalog_json, quote_outputs, row_to_request

__all__ = [
    "RFQEngineSpec",
    "RFQInputMode",
    "RFQLegValue",
    "RFQObjectInput",
    "RFQPositionInput",
    "RFQQuote",
    "RFQQuoteStatus",
    "RFQRequest",
    "RFQTarget",
    "RFQTargetBasis",
    "RFQTargetLabel",
    "RFQTermsheetInput",
    "RFQUnknownSpec",
    "RFQService",
    "quote_rfq",
    "PRODUCT_SPECS",
    "RowError",
    "RowRequest",
    "catalog_json",
    "quote_outputs",
    "row_to_request",
]
