"""External (non-KB) indicators: collection, provenance and leak-free alignment to the weekly forecast origins.

Nothing in this package changes a forecast by itself. An indicator is used by the engine only through `fit_engine(extra_features=...)` for a
candidate that was explicitly selected; the production default uses none.
"""
