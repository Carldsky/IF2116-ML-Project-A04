"""Fitur turunan. Semua dihitung per baris sehingga tidak menimbulkan data leakage."""
NEW_FEATURES = ["Hours_x_PrevScores", "Papers_per_Hour", "Hours_Squared", "PrevScores_Squared"]


def add_features(data):
    data = data.copy()
    data["Hours_x_PrevScores"] = data["Hours Studied"] * data["Previous Scores"]
    data["Papers_per_Hour"] = data["Sample Question Papers Practiced"] / data["Hours Studied"]
    data["Hours_Squared"] = data["Hours Studied"] ** 2
    data["PrevScores_Squared"] = data["Previous Scores"] ** 2
    return data
