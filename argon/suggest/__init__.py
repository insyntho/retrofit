"""The rewrite-suggester: a learned ranking of library pieces for a span of the word.

It only reorders a span's menu within equal cost (and may cap how many of one cost are tried).
It never invents a piece, never skips a cheaper cost, and its order never changes what the
T2L judge accepts. Without it the compressor tries every piece of a cost; with it, the likely
ones first.
"""
