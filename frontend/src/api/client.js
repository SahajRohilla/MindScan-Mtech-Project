// frontend/src/api/client.js

import axios from "axios";

const api = axios.create({
  baseURL: "http://localhost:8000",
  timeout: 60000,         // 60s — SHAP can be slow
  headers: {
    "Content-Type": "application/json"
  }
});

export async function predict(text, phqScore, explain = true) {
  const { data } = await api.post("/predict", {
    text,
    phq_score: phqScore || null,
    explain
  });
  return data;
}

export async function getAttention(text) {
  const { data } = await api.post("/attention", {
    text,
    explain: false
  });
  return data;
}

export async function batchPredict(texts) {
  const { data } = await api.post("/batch_predict", texts);
  return data;
}

export async function getLabels() {
  const { data } = await api.get("/labels");
  return data;
}

export default api;