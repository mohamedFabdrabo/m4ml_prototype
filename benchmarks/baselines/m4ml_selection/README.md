# CIFAR-100 selection baseline

The selection experiment uses a CIFAR-adapted ResNet-18 with GroupNorm. It
selects seven of ten clients per round and trains from scratch with Adam. Its
RDF selection and random modes share the same model, training settings and
training/validation split; see `pyproject.toml` for the current parameters.
RDF selection first chooses the seven-client combination closest to the full
training class distribution. Later rounds use fine-class validation errors,
complementary class counts and a soft participation penalty in SPARQL. The
server reads the partitions centrally; this is not privacy-preserving and does
not guarantee higher accuracy.
The direct Flower FedAvg baseline uses
`deploy/compose/scalability/flower/cifar100_10_selection.yaml`.
For commands and limitations, see
[the deployment guide](../../../deploy/README.md#cifar-100-dynamic-selection-experiment).

The new model is larger than the previous CNN; runtime and resource requirements
will increase, and old CNN checkpoints are not compatible. The accuracy target
is not guaranteed. Compare the modes under matched conditions and use validation,
not the test set, to choose training settings.
