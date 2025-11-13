import pickle #used for erialization and deserialization.(converting into bytestream(object))

# Path to your file
file_path = "index/metadata_index.json"

# Load the pickle file
with open(file_path, "rb") as f: #to read files as binary
    data = pickle.load(f)

# Print or inspect
print(type(data))
print(data)
