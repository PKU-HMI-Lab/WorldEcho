"""Copy into your installed Python package and implement the two methods."""

from worldecho.records import GenerationRequest, GeneratedVideo


class MyACWM:
    def load(self, config: dict, device: str) -> None:
        # Load your model once here. Keep model-specific dependencies in this method.
        raise NotImplementedError("load your model and weights here")

    def generate(self, request: GenerationRequest) -> GeneratedVideo:
        # Convert the documented action convention to your model's inputs.
        # Return native head-camera uint8 RGB frames and their timestamps.
        raise NotImplementedError("return your generated video here")
