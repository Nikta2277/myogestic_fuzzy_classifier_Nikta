from typing import Any

import numpy as np

from myogestic.gui.widgets.templates.output_system import OutputSystemTemplate
from myogestic.gui.widgets.visual_interfaces.virtual_hand_interface.setup_interface import (
    VirtualHandInterface_SetupInterface,
)

PREDICTION2INTERFACE_MAP = {
    -1: "Rejected Sample",
    0: "[0, 0, 0, 0, 0, 0, 0, 0, 0]",
    1: "[0, 0, 1, 0, 0, 0, 0, 0, 0]",
    2: "[1, 0, 0, 0, 0, 0, 0, 0, 0]",
    3: "[0, 0, 0, 1, 0, 0, 0, 0, 0]",
    4: "[0, 0, 0, 0, 1, 0, 0, 0, 0]",
    5: "[0, 0, 0, 0, 0, 1, 0, 0, 0]",
    6: "[0.67, 1, 1, 1, 1, 1, 0, 0, 0]",
    7: "[0.45, 1, 0.6, 0, 0, 0, 0, 0, 0]",
    8: "[0.55, 1, 0.65, 0.65, 0, 0, 0, 0, 0]",
}


class VirtualHandInterface_OutputSystem(OutputSystemTemplate):
    def __init__(self, main_window, prediction_is_classification: bool) -> None:
        super().__init__(main_window, prediction_is_classification)

        if self._main_window.selected_visual_interface is None:
            raise ValueError("No visual interface selected.")

        if not isinstance(
            self._main_window.selected_visual_interface.setup_interface_ui,
            VirtualHandInterface_SetupInterface,
        ):
            raise ValueError("Selected interface is not Virtual Hand Interface.")

        self._outgoing_message_signal = self._main_window.selected_visual_interface.outgoing_message_signal

    def _to_class_id(self, prediction: Any) -> int:
        if prediction is None:
            return -1
        if isinstance(prediction, dict) and "pred" in prediction:
            try:
                return int(prediction["pred"])
            except Exception:
                return -1
        if isinstance(prediction, (list, tuple)) and len(prediction) > 0:
            try:
                return int(prediction[0])
            except Exception:
                return -1
        try:
            if isinstance(prediction, np.ndarray):
                prediction = prediction.reshape(-1)[0]
            return int(prediction)
        except Exception:
            return -1

    def _process_prediction__classification(self, prediction: Any) -> bytes:
        pred_id = self._to_class_id(prediction)
        msg = PREDICTION2INTERFACE_MAP.get(pred_id, PREDICTION2INTERFACE_MAP[-1])
        return msg.encode("utf-8")

    def _process_prediction__regression(self, prediction: Any) -> bytes:
        return str(prediction).encode("utf-8")

    def send_prediction(self, prediction: Any) -> None:
        self._outgoing_message_signal.emit(self.process_prediction(prediction))

    def close_event(self, event):
        pass
