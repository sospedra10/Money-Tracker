import "@mantine/core/styles.css";

import React from "react";
import ReactDOM from "react-dom/client";
import { createTheme, MantineProvider } from "@mantine/core";

import { App } from "./App";
import "./styles.css";

const theme = createTheme({
  primaryColor: "cyan",
  defaultRadius: "md",
  fontFamily: 'Aptos, "Segoe UI Variable", sans-serif',
  headings: {
    fontFamily: '"Aptos Display", "Segoe UI Variable Display", sans-serif',
    fontWeight: "700",
  },
});

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <MantineProvider defaultColorScheme="dark" theme={theme}>
      <App />
    </MantineProvider>
  </React.StrictMode>,
);
