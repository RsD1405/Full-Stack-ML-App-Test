import { useState } from 'react'
import reactLogo from './assets/react.svg'
import viteLogo from '/vite.svg'

function App() {
  const [X1, setX1] = useState(0);
  const [X2, setX2] = useState(0);
  const [X3, setX3] = useState(0);
  const [pred, setPred] = useState(0);
  const [mse, setMse] = useState(0);
  const [r2, setR2] = useState(0);

  async function getPrediction() {
    const response = await fetch("http://localhost:8000/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        x1: X1,
        x2: X2,
        x3: X3
      })
    });

    const data = await response.json();

    setPred(data.prediction);
    setMse(data.test_mse);
    setR2(data.test_r2);
  }

  return (
    <>
      <div>
        <input
      type='number'
      placeholder='X1'
      value={X1}
      onChange={(e) => setX1(e.target.value)}
      />
      <br/>
      <input
      type='number'
      placeholder='X2'
      value={X2}
      onChange={(e) => setX2(e.target.value)}
      />
      <br/>
      <input
      type='number'
      placeholder='X3'
      value={X3}
      onChange={(e) => setX3(e.target.value)}
      />
      <br/>
      <button onClick={getPrediction}>Predict</button>
      <br/>
      <h3>Result:</h3>
      <p>
        <strong>Prediction: </strong>
        {pred} <br/>
        <strong>Test MSE: </strong>
        {mse} <br/>
        <strong>Test R2: </strong>
        {r2}
      </p>
      </div>
    </>
  );
}

export default App
