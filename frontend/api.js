
import axios from "axios";

// Backend API configuration
const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "",
  timeout: 60000,
  headers: {
    Accept: "application/json",
  },
});

// Common error handler
export const getApiError = (error) => {
  if (error.response) {
    return (
      error.response.data?.detail ||
      `Server error: ${error.response.status}`
    );
  }

  if (error.request) {
    return "Cannot connect to TerraSpectra backend. Check whether the server is running.";
  }

  return error.message || "An unexpected error occurred.";
};

// Check backend health
export const checkBackendHealth = async () => {
  const response = await api.get("/health/");
  return response.data;
};

// Get general API status
export const getApiStatus = async () => {
  const response = await api.get("/api/status");
  return response.data;
};

// Get dataset information
export const getDatasetInfo = async () => {
  const response = await api.get("/dataset/info");
  return response.data;
};

// Check prediction service
export const getPredictionStatus = async () => {
  const response = await api.get("/prediction/status");
  return response.data;
};

// Check dataset analysis service
export const getAnalysisStatus = async () => {
  const response = await api.get("/analysis/status");
  return response.data;
};

// Analyze uploaded hyperspectral dataset
export const analyzeDataset = async (file) => {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post(
    "/analysis/analyze",
    formData
  );

  return response.data;
};

// Check model comparison service
export const getModelComparisonStatus = async () => {
  const response = await api.get(
    "/model-comparison/status"
  );

  return response.data;
};

// Compare machine learning models
export const compareModels = async (file, selectedModels) => {
  const formData = new FormData();

  formData.append("file", file);
  formData.append("models", JSON.stringify(selectedModels));

  const response = await api.post(
    "/model-comparison/compare",
    formData
  );

  return response.data;
};

export default api;
