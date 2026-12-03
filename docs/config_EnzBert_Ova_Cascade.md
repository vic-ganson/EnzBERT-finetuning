# Config file to fine-tune EnzBert with the hierarchical tree-distance loss (Ramaswamy OVA-Cascade)

Continues training `EnzBert_SwissProt_2021_04` (encoder **and** classification head) with
`L = (1 - alpha) * CE + alpha * E_p[tree_distance(c, y)]`, so that the softmax mass reflects
EC subtree confidence, which the Ramaswamy OVA-Cascade predictor needs. Put it in
`data/models/fine_tune_models/EnzBert_Ova_Cascade/config.json` and run:

```
python training.py data/models/fine_tune_models/EnzBert_Ova_Cascade/config.json
```

Set the second model param to `true` to freeze the encoder and train only the head.

```json
{
    "type": "fine_tuning",
    "starting_model": {
        "type": "from_fine_tuned",
        "path_model": "fine_tune_models/EnzBert_SwissProt_2021_04/classif_EC_pred_lvl_4.pth",
        "path_label_vocab": "fine_tune_models/EnzBert_SwissProt_2021_04/classif_EC_pred_lvl_4_vocab.pth",
        "path_vocab": "pre_trained_models/30_layer_uniparc+BFD/vocab.pkl"
    },
    "log_and_save": {
        "type": "nb_time_per_epoch",
        "log": 5,
        "save": 2,
        "frequency_train_metrics": 0.1
    },
    "training_strategy": "classic",
    "tasks": [
        {
            "unique_task_name": "classif_EC_pred_lvl_4",
            "batch_size": 4,
            "theorical_batch_size": 4,
            "limit_size_input_prot": 1024,
            "data_path": "SwissProt_2021_04",
            "dataset_type": {
                "name": "Classification_per_prot_dataset",
                "params": []
            },
            "balanced_dataset": false,
            "col_name_input": "sequence",
            "col_name_output": "ec_number",
            "model": {
                "name": "Transformer_classif_per_prot_layer_norm",
                "params": [
                    0.2,
                    false
                ]
            },
            "loss": {
                "name": "HierarchicalTreeDistance",
                "param": 0.4
            },
            "optimizer": {
                "name": "Adam",
                "lr": 0.00005
            },
            "max_grad_norm": 1.0,
            "lr_scheduler": {
                "name": "StepLR",
                "params": [
                    1,
                    0.8
                ]
            },
            "metrics": [
                {
                    "name": "accuracy",
                    "converter": "proba_to_pred"
                }
            ],
            "save_even_if_worse": false,
            "stoping_criteria": {
                "name": "nb_epoch",
                "params": [
                    3
                ]
            }
        }
    ]
}
```
