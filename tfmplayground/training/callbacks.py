from abc import ABC, abstractmethod
from datetime import datetime

import torch
from sklearn.metrics import r2_score, roc_auc_score

from tfmplayground.configs.evaluation import EvaluationConfig
from tfmplayground.evaluation.evaluation import get_openml_predictions
from tfmplayground.interface import TabularClassifier, TabularRegressor
from tfmplayground.models.base import TabularFoundationModel
from tfmplayground.utils import Experiment


def format_step_time(step_time: float) -> str:
    """
    gives seconds per step when a step takes a second or more, steps per second otherwise
    """
    if step_time >= 1:
        return f"{step_time:.2f} s/step"
    return f"{1 / step_time:.2f} steps/s"


class Callback(ABC):
    """Abstract base class for callbacks."""

    @abstractmethod
    def on_eval(self, step: int, step_time: float, loss: float, model, **kwargs):
        """
        Called every eval_every steps and after the last step.

        Args:
            step (int): The number of optimizer steps so far.
            step_time (float): Mean training time per step since the last eval in seconds.
            loss (float): Mean loss since the last eval.
            model: The model being trained.
            **kwargs: Additional arguments.
        """
        pass

    @abstractmethod
    def close(self):
        """
        Called to release any resources or perform cleanup.
        """
        pass


class BaseLoggerCallback(Callback):
    """Abstract base class for logger callbacks."""

    pass


class ConsoleLoggerCallback(BaseLoggerCallback):
    """Logger callback that prints step information to the console."""

    def on_eval(self, step: int, step_time: float, loss: float, model, **kwargs):
        print(f"Step {step:7d} | {format_step_time(step_time)} | Mean Loss {loss:5.2f}", flush=True)

    def close(self):
        """Nothing to clean up for print logger."""
        pass


class TensorboardLoggerCallback(BaseLoggerCallback):
    """Logger callback that logs step information to TensorBoard."""

    def __init__(self, log_dir: str):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=log_dir)

    def on_eval(self, step: int, step_time: float, loss: float, model, **kwargs):
        self.writer.add_scalar("Loss/train", loss, step)
        self.writer.add_scalar("Time/step", step_time, step)

    def close(self):
        self.writer.close()


class WandbLoggerCallback(BaseLoggerCallback):
    """Logger callback that logs step information to Weights & Biases."""

    def __init__(self, project: str, name: str = None, config: dict = None, log_dir: str = None):
        """
        Initializes a WandbLoggerCallback.

        Args:
            project (str): The name of the wandb project.
            name (str, optional): The name of the run. Defaults to None.
            config (dict, optional): Configuration dictionary for the run. Defaults to None.
            log_dir (str, optional): Directory to save wandb logs. Defaults to None.
        """
        try:
            import wandb

            self.wandb = wandb  # store wandb module to avoid import if not used
            wandb.init(project=project, name=name, id=name, config=config, dir=log_dir, resume="allow")
        except ImportError as e:
            raise ImportError("wandb is not installed. Install it with: pip install wandb") from e

    def on_eval(self, step: int, step_time: float, loss: float, model, **kwargs):
        log_dict = {"step": step, "loss": loss, "step_time": step_time}
        self.wandb.log(log_dict)

    def close(self):
        self.wandb.finish()


class ExperimentCallback(BaseLoggerCallback):
    """
    keeps experiment informed of training progress
    """

    def __init__(self, experiment: Experiment) -> None:
        """
        starts experiment log for this run
        """
        self.experiment = experiment
        self.experiment.log(f"experiment: {self.experiment.id}", console=True)

    def on_eval(
        self,
        step: int,
        step_time: float,
        loss: float,
        model: TabularFoundationModel,
        **kwargs,
    ) -> None:
        """
        records progress since last eval
        """
        self.experiment.log(f"step {step} | {format_step_time(step_time)} | mean loss {loss:.2f}")

    def close(self) -> None:
        """
        closes run with time it took
        """
        minutes = (datetime.now() - self.experiment.started).total_seconds() / 60
        self.experiment.log(f"runtime: {minutes:.2f} mins")


class ExperimentEvaluationCallback(ExperimentCallback):
    """
    measures how good model is while it trains
    """

    def __init__(
        self,
        experiment: Experiment,
        config: EvaluationConfig,
        device: str | torch.device,
    ) -> None:
        """
        takes what evaluation needs
        """
        super().__init__(experiment)
        self.config = config
        self.device = device

    def close(self) -> None:
        """
        closes run, then ranks last checkpoint on tabarena when asked
        """
        super().close()
        if self.config.tabarena_subset is None:
            return
        from tfmplayground.evaluation.tabarena import evaluate_on_tabarena, tabarena_version

        started = datetime.now()
        row = evaluate_on_tabarena(
            self.experiment.last_checkpoint_path,
            self.experiment.dir / self.config.tabarena_dir,
            self.config,
        )
        minutes = (datetime.now() - started).total_seconds() / 60
        self.experiment.log("tabarena:", console=True)
        self.experiment.log(f"  version: {tabarena_version()}", console=True)
        self.experiment.log(f"  elo: {row['elo']:.0f} (+{row['elo+']:.0f}/-{row['elo-']:.0f})", console=True)
        self.experiment.log(f"  rank: {row['rank']:.2f}", console=True)
        self.experiment.log(f"  winrate: {row['winrate']:.2f}", console=True)
        self.experiment.log(f"  runtime: {minutes:.2f} mins", console=True)

    def predictions(self, model: TabularClassifier | TabularRegressor) -> dict[str, tuple]:
        """
        asks model to predict tasks chosen for evaluation
        """
        return get_openml_predictions(
            model=model,
            tasks=self.config.tasks,
            max_n_features=self.config.max_n_features,
            max_n_samples=self.config.max_n_samples,
        )

    def evaluate(self, model: TabularFoundationModel, **kwargs) -> list[float]:
        """
        leaves scoring to subclass, because metric follows problem
        """
        raise NotImplementedError

    def on_eval(
        self,
        step: int,
        step_time: float,
        loss: float,
        model: TabularFoundationModel,
        **kwargs,
    ) -> None:
        """
        scores model and records how good it is at this step
        """
        scores = self.evaluate(model, **kwargs)
        if not scores:
            raise ValueError("scores are empty, nothing to average")
        mean = sum(scores) / len(scores)
        self.experiment.score = mean
        fields = [
            f"step {step}",
            format_step_time(step_time),
            f"mean loss {loss:.2f}",
            f"{self.metric} {mean:.2f}",
            f"tasks {len(scores)}",
        ]
        line = " | ".join(fields)
        self.experiment.log(line, console=True)


class ClassifierExperimentEvaluationCallback(ExperimentEvaluationCallback):
    """
    measures classifier quality with roc auc
    """

    metric = "mean roc auc"

    def evaluate(self, model: TabularFoundationModel, **kwargs) -> list[float]:
        """
        scores model as classifier on every task
        """
        classifier = TabularClassifier(model, self.device)
        predictions = self.predictions(classifier)
        scores = [roc_auc_score(y_true, y_proba, multi_class="ovr") for y_true, _, y_proba in predictions.values()]
        return scores


class RegressorExperimentEvaluationCallback(ExperimentEvaluationCallback):
    """
    measures regressor quality with r2
    """

    metric = "mean r2"

    def evaluate(self, model: TabularFoundationModel, **kwargs) -> list[float]:
        """
        scores model as regressor on every task
        """
        regressor = TabularRegressor(model, device=self.device)
        predictions = self.predictions(regressor)
        scores = [r2_score(y_true, y_pred) for y_true, y_pred, _ in predictions.values()]
        return scores
