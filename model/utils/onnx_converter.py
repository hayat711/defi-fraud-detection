import os 
import json
import torch

def save_model_as_onnx(model, model_name, dummy_input, save_dir="onnx_models"):
    """
    Converts a trained model to ONNX format and saves it to a specified directory.

    Parameters:
    - model: trained model
    - model_name: name of the model
    - dummy_input: sample input data for conversion (must be a PyTorch tensor)
    - save_dir: directory to save the ONNX model
    """
    os.makedirs(save_dir, exist_ok=True)
    onnx_file_path = os.path.join(save_dir, f"{model_name}.onnx")  # Specify filename

    try:
        # Convert the model to ONNX format
        torch.onnx.export(
            model,
            dummy_input,  # Model input (or a tuple for multiple inputs)
            onnx_file_path,  # Filepath to save the ONNX model
            export_params=True,        # Store the trained parameter weights inside the model file
            opset_version=18,          # ONNX version to export the model to
            input_names=["input"],     # The model's input names
            output_names=["output"],   # The model's output names
            dynamic_axes={"input": {0: "batch_size"},    # Variable length axes
                          "output": {0: "batch_size"}}
        )

        print(f"Model successfully converted and saved as ONNX format at {onnx_file_path}")

        # Prepare input data for the zk-SNARK circuit
        data_array = dummy_input.detach().numpy().reshape([-1]).tolist()
        input_path = os.path.join(save_dir, f"{model_name}_input.json")
        
        data = dict(input_data=[data_array])
        with open(input_path, "w") as f:
            json.dump(data, f)
        print(f"Input data successfully written to {input_path}")

    except Exception as e:
        print(f"Failed to convert and save the model '{model_name}' as ONNX format: {e}")
