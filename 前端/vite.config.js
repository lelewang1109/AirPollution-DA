import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

export default defineConfig({
  publicDir: fileURLToPath(new URL("../后端/results/frontend", import.meta.url)),
});
