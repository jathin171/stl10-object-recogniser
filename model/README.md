Put the exported files from the Colab notebook here:

- `model.pt` (final notebook) or `best_model.pt` (Milestone 2): the weights (state_dict)
- `config.json`: input size and normalisation statistics
- `classes.json`: class names, in the model's output order
- `parity/`: three input images and the notebook's probabilities for them (final notebook only)

The app reads every preprocessing value from these files. Nothing is typed in by hand.
