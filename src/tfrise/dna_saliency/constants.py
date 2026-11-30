"""Fixed physical axes used for the reported DNA analysis."""

LENGTH = 1_048_576
TSS_BASE_INDEX = 524_287
TSS = TSS_BASE_INDEX
DIMENSION = 3072
SEEDS = 100
TF_COUNT = 510
CROP = 20_000
CROP_START, CROP_END = TSS - 10_000, TSS + 10_000
CONDITIONS = ("real", "tf_shuffle", "tss_shuffle")
DISTANCE_BANDS = (
    ("full", 0, 524_289),
    ("0-1kb", 0, 1000),
    ("1-10kb", 1000, 10_000),
    ("10-100kb", 10_000, 100_000),
    ("100kb-input_edge", 100_000, 524_289),
)
BANDS = tuple(x[0] for x in DISTANCE_BANDS)
SUBTYPES = ("PLS", "pELS", "dELS", "CA-H3K4me3", "CA-CTCF", "CA-TF", "CA", "TF")
CLASSES = ("all_cCRE",) + SUBTYPES
SUMMARY_CLASSES = ("Non-cCRE",) + CLASSES
