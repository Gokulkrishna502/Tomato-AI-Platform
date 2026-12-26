
import { useState } from 'react';

function Home() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState('');

  const handleImage = (event) => {
    const file = event.target.files[0];

    if (!file) return;

    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      setResult('Please select a JPG, PNG or WEBP image.');
      return;
    }

    if (file.size > 5 * 1024 * 1024) {
      setResult('Image size must not exceed 5 MB.');
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult('');
  };

  const uploadImage = async () => {
    if (!image) {
      setResult('Please select a tomato leaf image first.');
      return;
    }

    const formData = new FormData();
    formData.append('file', image);

    try {
      setLoading(true);
      setResult('');

      const response = await fetch(
        'http://127.0.0.1:8000/api/upload-image',
        {
          method: 'POST',
          body: formData
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Upload failed');
      }

      setResult('Image uploaded successfully!');
    } catch (error) {
      setResult(error.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="header">
        <div className="brand">🍅 Tomato AI</div>
        <p>Intelligent Tomato Disease Detection Platform</p>
      </header>

      <main className="container">
        <section className="hero">
          <span className="tag">SMART AGRICULTURE TECHNOLOGY</span>
          <h1>Protect Your Tomato Plants with AI</h1>
          <p>
            Upload a tomato leaf image to begin your
            intelligent disease detection workflow.
          </p>
        </section>

        <section className="upload-card">
          <h2>Upload Tomato Leaf Image</h2>
          <p className="subtitle">
            Select a clear JPG, PNG or WEBP image (maximum 5 MB).
          </p>

          <label className="upload-box">
            {preview ? (
              <img src={preview} alt="Tomato leaf preview" />
            ) : (
              <div className="upload-placeholder">
                <span className="camera">📷</span>
                <h3>Choose your leaf image</h3>
                <p>Click here to browse your files</p>
              </div>
            )}

            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={handleImage}
              hidden
            />
          </label>

          {image && (
            <p className="filename">
              Selected: {image.name}
            </p>
          )}

          <button
            className="upload-button"
            onClick={uploadImage}
            disabled={loading}
          >
            {loading ? 'Uploading...' : 'Upload Image'}
          </button>

          {result && (
            <p className="result" role="status">
              {result}
            </p>
          )}
        </section>

        <section className="features">
          <div className="feature">
            <span>🌱</span>
            <h3>Smart Agriculture</h3>
            <p>Technology-assisted plant monitoring.</p>
          </div>

          <div className="feature">
            <span>🤖</span>
            <h3>AI Detection</h3>
            <p>AI disease analysis integration is coming next.</p>
          </div>

          <div className="feature">
            <span>☁️</span>
            <h3>Cloud Storage</h3>
            <p>Secure image upload using Supabase.</p>
          </div>
        </section>
      </main>

      <footer>
        © 2026 Tomato AI Platform | Smart Agriculture Technology
      </footer>
    </div>
  );
}

export default Home;
