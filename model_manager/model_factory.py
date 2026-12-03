"""
This module define Model_factory
"""
# Obliger d'utiliser le sys path append car le structure de chargement de model_ENCODER
#  doit etre la meme que lors de la sauvegarde dans l'ancien projet
import sys
import logging
import torch
from models_architectures.transformer_classif_per_prot import (
    TransformerClassifPerProt,
)
from models_architectures.transformer_classif_per_prot_layer_norm import (
    TransformerClassifPerProtLayerNorm,
)
from models_architectures.Transformer_project_GO_poincare_ball import (
    TransformerProjectGOPoincareBall,
)
from models_architectures.Transformer_project_GO_poincare_ball_V2 import (
    TransformerProjectGOPoincareBallV2,
)
from models_architectures.Transformer_project_GO_baseline import TransformerGOBaseline
from models_architectures.transformer_classif_per_prot_layer_norm_concat import (
    TransformerClassifPerProtLayerNormConcat,
)
from models_architectures.transformer_classif_per_prot_cnn import (
    TransformerClassifPerProtConv,
)
from models_architectures.transformer_classif_per_prot_like_ensemble import (
    TransformerClassifPerProtLikeEnsemble,
)
from models_architectures.transformer_classif_per_prot_ec_hierarchy import (
    TransformerClassifPerProtECHierarchy,
)
from models_architectures.transformer_classif_per_prot_apriori import (
    TransformerClassifPerProtApriori,
)
from models_architectures.transformer_classif_per_prot_change_all_dropout import (
    TransformerClassifPerProtChangeDropout,
)
from models_architectures.transformer_classif_per_prot_more_expressive import (
    TransformerClassifPerProtMoreExpressive,
)
from models_architectures.transformer_classif_per_prot_more_expressive_and_layer_norm import (
    TransformerClassifPerProtMoreExpressiveAndLayerNorm,
)

from models_architectures.transformer_classif_per_amino_acid import (
    TransformerClassifPerAminoAcid,
)
from models_architectures.transformer_classif_per_prot_no_cls import (
    TransformerClassifPerProtNoCls,
)
from models_architectures.transformer_classif_contact import TransformerClassifContact
from models_architectures.transformer_lm import TransformerLM
from models_architectures.transformer_regression_per_prot import (
    TransformerRegressionPerProt,
)
from models_architectures.transformer_structure_prediction import (
    TransformerStructurePrediction,
)
from models_architectures.model_ENCODER import model_ENCODER
from models_architectures.transformer_embedder import TransformerEmbedder

sys.path.append("models_architectures/")
# from model_ENCODER import EncoderModel


class ModelFactory:
    """
    This class is a factory to get model object from their name
    """

    def __init__(self, config, dataset_manager):
        self.config = config
        self.dataset_manager = dataset_manager

    def create_all_models(self):
        all_models = []
        for index, task_param in enumerate(self.config.tasks):
            model = self.create_one_model(task_param, index)
            all_models.append(model)
        return all_models

    def create_one_model(self, task_param, index) -> torch.nn.Module:
        config = self.config
        if config.starting_model.type == "from_scratch":
            if task_param.model["name"] == "New_Transformer_LM":
                param_transformer = task_param.model["params"]
                n_token = len(config.vocab)
                logging.debug("There is %s letter in the vocab", n_token)
                starting_model = model_ENCODER(n_token, *param_transformer)
                starting_model.pad_indice = config.vocab["p"]
                starting_model = torch.nn.DataParallel(starting_model)
                starting_model = TransformerEmbedder(starting_model, config.vocab["p"])
            else:
                raise RuntimeError("type starting model inconnu")
        elif config.starting_model.type == "from_fine_tuned":
            # path_model is a full task model (embedder + classification head), e.g.
            # fine_tune_models/EnzBert_SwissProt_2021_04/classif_EC_pred_lvl_4.pth
            fine_tuned_model = torch.load(
                config.root_models + config.starting_model.path_model,
                map_location="cpu",
            )
            starting_model = fine_tuned_model.transformer_embedder
        else:
            # On load le modele
            starting_model = torch.load(
                config.root_models + config.starting_model.path_model,
                map_location=config.device,
            )

        if task_param.model["name"] == "Transformer_classif_per_prot":
            model_classif = TransformerClassifPerProt(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
            )
            logging.debug(
                "La projection du modele est %s", model_classif.classe_embedding
            )
        elif task_param.model["name"] == "Transformer_classif_per_prot_layer_norm":
            dropout = task_param.model["params"][0]
            if len(task_param.model["params"]) > 1:
                train_only_last_layer = task_param.model["params"][1]
            else:
                train_only_last_layer = False
            model_classif = TransformerClassifPerProtLayerNorm(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                dropout,
                train_only_last_layer,
            )
        elif task_param.model["name"] == "Transformer_Project_GO_PoincareBall":
            model_classif = TransformerProjectGOPoincareBall(
                starting_model, self.dataset_manager.task_vocabs[index]
            )
        elif task_param.model["name"] == "Transformer_Project_GO_PoincareBallV2":
            model_classif = TransformerProjectGOPoincareBallV2(
                starting_model, self.dataset_manager.task_vocabs[index]
            )
        elif task_param.model["name"] == "TransformerGOBaseline":
            model_classif = TransformerGOBaseline(
                starting_model, self.dataset_manager.task_vocabs[index]
            )
        elif task_param.model["name"] == "Transformer_classif_per_prot_EC_hierarchy":
            dropout = task_param.model["params"][0]
            if len(task_param.model["params"]) > 1:
                train_only_last_layer = task_param.model["params"][1]
            else:
                train_only_last_layer = False
            model_classif = TransformerClassifPerProtECHierarchy(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                dropout,
                train_only_last_layer,
                self.dataset_manager.task_vocabs[index],
            )
        elif task_param.model["name"] == "Transformer_classif_per_prot_conv":
            model_classif = TransformerClassifPerProtConv(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
                task_param.model["params"][1],
                task_param.model["params"][2],
                task_param.model["params"][3],
            )
        elif (
            task_param.model["name"] == "Transformer_classif_per_prot_layer_norm_concat"
        ):
            model_classif = TransformerClassifPerProtLayerNormConcat(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
                task_param.model["params"][1],
                task_param.model["params"][2],
                task_param.model["params"][3],
            )

        elif task_param.model["name"] == "Transformer_classif_per_prot_with_apriori":
            model_classif = TransformerClassifPerProtApriori(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
            )
        elif task_param.model["name"] == "transformer_classif_per_prot_like_ensemble":
            model_classif = TransformerClassifPerProtLikeEnsemble(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
                task_param.model["params"][1],
            )
        elif task_param.model["name"] == "Transformer_classif_per_prot_no_cls":
            model_classif = TransformerClassifPerProtNoCls(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
            )
        elif (
            task_param.model["name"] == "Transformer_LM"
            or task_param.model["name"] == "New_Transformer_LM"
        ):
            model_classif = TransformerLM(starting_model)
        elif task_param.model["name"] == "TransformerClassifPerProtChangeDropout":
            model_classif = TransformerClassifPerProtChangeDropout(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
            )
        elif task_param.model["name"] == "Transformer_classif_per_prot_more_expressive":
            model_classif = TransformerClassifPerProtMoreExpressive(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
                task_param.model["params"][1],
            )
        elif (
            task_param.model["name"]
            == "Transformer_classif_per_prot_more_expressive_and_layer_norm"
        ):
            model_classif = TransformerClassifPerProtMoreExpressiveAndLayerNorm(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
                task_param.model["params"][1],
            )
        elif task_param.model["name"] == "Transformer_classif_per_amino_acid":
            model_classif = TransformerClassifPerAminoAcid(
                starting_model,
                self.dataset_manager.get_nb_labels(index),
                task_param.model["params"][0],
            )
        elif task_param.model["name"] == "Transformer_classif_contact":
            model_classif = TransformerClassifContact(
                starting_model, task_param.model["params"][0]
            )
        elif task_param.model["name"] == "Transformer_regression_per_prot":
            model_classif = TransformerRegressionPerProt(
                starting_model, task_param.model["params"][0]
            )
        elif task_param.model["name"] == "Transformer_structure":
            model_classif = TransformerStructurePrediction(
                starting_model, task_param.model["params"][0]
            )
        else:
            raise RuntimeError("type de model inconnu")

        if config.starting_model.type == "from_fine_tuned":
            self.transfer_classif_head(fine_tuned_model, model_classif, index)
            del fine_tuned_model

        model_classif = model_classif.to("cpu")
        logging.info("Le model est sur %s", next(model_classif.parameters()).device)

        return model_classif

    def transfer_classif_head(self, fine_tuned_model, model_classif, index):
        """
        Copy the classification head of a fine-tuned model into the new model, class by
        class, matching labels by name through the two label vocabularies (the new
        vocab is rebuilt from the dataset, so indices are not guaranteed to match).
        Classes absent from the old vocab keep their fresh initialisation.
        """
        path_old_vocab = getattr(self.config.starting_model, "path_label_vocab", None)
        if path_old_vocab is None:
            raise RuntimeError(
                "starting_model.path_label_vocab is required with from_fine_tuned"
            )
        old_vocab = torch.load(self.config.root_models + path_old_vocab)
        new_vocab = self.dataset_manager.get_vocab(index)
        pairs = [
            (new_idx, old_vocab[label])
            for label, new_idx in new_vocab.items()
            if label in old_vocab
        ]
        old_state = fine_tuned_model.state_dict()
        new_state = model_classif.state_dict()
        head_keys = [
            key
            for key in new_state
            if not key.startswith("transformer_embedder.")
            and key in old_state
            and new_state[key].dim() >= 1
            and new_state[key].shape[0] == len(new_vocab)
            and old_state[key].shape[0] == len(old_vocab)
        ]
        if not head_keys:
            raise RuntimeError("No per-class head parameters found to transfer")
        new_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        old_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        with torch.no_grad():
            for key in head_keys:
                new_state[key][new_idx] = old_state[key][old_idx].to(new_state[key].dtype)
        model_classif.load_state_dict(new_state)
        logging.info(
            "Transferred head %s for %d/%d classes (%d new classes freshly initialised)",
            head_keys,
            len(pairs),
            len(new_vocab),
            len(new_vocab) - len(pairs),
        )