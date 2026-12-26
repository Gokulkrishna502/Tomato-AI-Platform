
import { useState } from "react";
import diseaseInfo from "../data/diseaseInfo";

const API_URL = "http://127.0.0.1:8000";

function Home() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Handle image selection
  const handleImageChange = (event) => {
    const selectedFile = event.target.files[0];

    if (!selectedFile) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(selectedFile.type)) {
      setError("Please select a JPG, PNG or WEBP image.");
      return;
    }

    if (selectedFile.size > 5 * 1024 * 1024) {
      setError("Image size must be below 5 MB.");
      return;
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
  };

  // Format disease name
  const formatDisease = (name) => {
    return name
      ?.replace(/^Tomato_?/, "")
      .replaceAll("_", " ")
      .trim();
  };

  // Send image to FastAPI
  const handlePredict = async () => {
    if (!file) {
      setError("Please select a tomato leaf image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_URL}/api/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);

    } catch (err) {
      setError(err.message || "Unable to connect to the AI server.");
    } finally {
      setLoading(false);
    }
  };

  // Get information for predicted disease
  const selectedDisease = result
    ? diseaseInfo[result.disease]
    : null;

  return (
    <div style={styles.page}>

      {/* Header */}
      <header style={styles.header}>
        <h1>🍅 Tomato AI Platform</h1>
        <p>AI-Powered Tomato Disease Detection</p>
      </header>

      {/* Main Content */}
      <main style={styles.container}>

        <h2>Tomato Leaf Disease Detection</h2>

        <p>
          Upload a tomato leaf image and let our
          AI model analyze the image.
        </p>

        {/* Image Upload */}
        <div style={styles.uploadBox}>

          <input
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={handleImageChange}
          />

          {preview && (
            <img
              src={preview}
              alt="Selected tomato leaf"
              style={styles.image}
            />
          )}

          <button
            onClick={handlePredict}
            disabled={loading || !file}
            style={{
              ...styles.button,
              opacity: loading || !file ? 0.6 : 1,
            }}
          >
            {loading ? "Analyzing..." : "Analyze Image"}
          </button>

        </div>

        {/* Loading Message */}
        {loading && (
          <p style={styles.info}>
            AI is analyzing your tomato leaf image...
          </p>
        )}

        {/* Error Message */}
        {error && (
          <div style={styles.error}>
            {error}
          </div>
        )}

        {/* Prediction Result */}
        {result && (
          <div style={styles.result}>

            <h2>Prediction Result</h2>

            <h3 style={styles.diseaseName}>
              {selectedDisease?.name ||
                formatDisease(result.disease)}
            </h3>

            <p>
              Confidence Score:{" "}
              <strong>
                {Number(result.confidence).toFixed(2)}%
              </strong>
            </p>

            <p>{result.message}</p>

            {/* Disease Information */}
            {selectedDisease ? (
              <div style={styles.diseaseInfo}>

                <h2>Disease Information</h2>

                <div style={styles.infoCard}>
                  <h3>Description</h3>
                  <p>{selectedDisease.description}</p>
                </div>

                <div style={styles.infoCard}>
                  <h3>Symptoms</h3>
                  <p>{selectedDisease.symptoms}</p>
                </div>

                <div style={styles.infoCard}>
                  <h3>Prevention</h3>
                  <p>{selectedDisease.prevention}</p>
                </div>

              </div>
            ) : (
              <p style={styles.note}>
                Additional information is not available
                for this prediction.
              </p>
            )}

            <p style={styles.note}>
              AI prediction is an initial screening result,
              not a confirmed agricultural diagnosis.
            </p>

          </div>
        )}

      </main>

      {/* Footer */}
      <footer style={styles.footer}>
        Tomato AI Platform | Powered by MobileNetV2
      </footer>

    </div>
  );
}

// CSS Styles
const styles = {

  page: {
    minHeight: "100vh",
    background: "#f0fdf4",
    fontFamily: "Arial, sans-serif",
    color: "#14532d",
  },

  header: {
    background: "#166534",
    color: "white",
    textAlign: "center",
    padding: "25px",
  },

  container: {
    maxWidth: "700px",
    margin: "40px auto",
    padding: "25px",
    background: "white",
    borderRadius: "15px",
    boxShadow: "0 4px 15px rgba(0,0,0,0.1)",
    textAlign: "center",
  },

  uploadBox: {
    marginTop: "25px",
    padding: "20px",
    border: "2px dashed #16a34a",
    borderRadius: "12px",
  },

  image: {
    display: "block",
    width: "100%",
    maxWidth: "350px",
    maxHeight: "300px",
    objectFit: "contain",
    margin: "20px auto",
    borderRadius: "10px",
  },

  button: {
    background: "#15803d",
    color: "white",
    border: "none",
    padding: "13px 25px",
    borderRadius: "8px",
    cursor: "pointer",
    marginTop: "20px",
    fontSize: "16px",
  },

  result: {
    marginTop: "25px",
    padding: "20px",
    background: "#dcfce7",
    borderRadius: "12px",
  },

  diseaseName: {
    color: "#166534",
    fontSize: "24px",
  },

  diseaseInfo: {
    marginTop: "25px",
    textAlign: "left",
  },

  infoCard: {
    background: "#ffffff",
    padding: "15px",
    marginTop: "12px",
    borderRadius: "10px",
    borderLeft: "4px solid #16a34a",
  },

  error: {
    marginTop: "20px",
    padding: "15px",
    background: "#fee2e2",
    color: "#991b1b",
    borderRadius: "8px",
  },

  info: {
    marginTop: "20px",
    color: "#166534",
  },

  note: {
    fontSize: "13px",
    color: "#475569",
    marginTop: "20px",
  },

  footer: {
    textAlign: "center",
    padding: "20px",
    color: "#166534",
  },

};

export default Home;
