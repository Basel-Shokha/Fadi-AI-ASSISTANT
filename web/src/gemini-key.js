// The Gemini API key is NOT stored in the repository. The deploy workflow passes the GitHub Actions secret
// GEMINI_API_KEY to the build as VITE_GEMINI_KEY. Without it, the FadiGemini option is hidden and the site uses
// our own model only. (Also restrict the key to https://basel-shokha.github.io/* in Google Cloud -> Credentials.)
export const GEMINI_DEFAULT_KEY = '';
