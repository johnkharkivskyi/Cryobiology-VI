"""Stack quality shared by the pipeline stages.

LOW_DYE_STACKS: the stacks the annotators marked as having too little dye (annotation v2, `slices_v2.csv`,
stack_quality = low_dye). The dead-zone models were neither trained nor evaluated on them, so their output there
is unverified. This is the only copy in the code; tests/test_stack_quality.py keeps the historical result files
and the documentation consistent with it.
"""

LOW_DYE_STACKS = frozenset({"009", "010", "011", "012", "013", "017", "024", "026", "027", "028"})
