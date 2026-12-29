import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import starlightLinksValidator from "starlight-links-validator";

const repo = "https://github.com/OpenLabAIVerification/poc-proof-useful-work";

export default defineConfig({
  site: "https://openlabaiverification.github.io",
  base: "/poc-proof-useful-work",
  trailingSlash: "always",
  integrations: [
    starlight({
      title: "What does Pearl cost?",
      description: "A measurement of Pearl's proof of useful work on one NVIDIA H100 NVL host, with every raw sample published.",
      favicon: "/favicon.svg",
      components: { Hero: "./src/components/Hero.astro" },
      social: [{ icon: "github", label: "GitHub", href: repo }],
      editLink: { baseUrl: `${repo}/edit/main/website/` },
      customCss: ["@fontsource-variable/geist", "@fontsource-variable/geist-mono", "./src/styles/theme.css"],
      expressiveCode: {
        themes: ["github-dark-default", "github-light-default"],
        styleOverrides: { borderRadius: "7px", frames: { shadowColor: "transparent" } },
      },
      sidebar: [
        { label: "How the protocol works", slug: "how-it-works" },
        { label: "What was timed", slug: "what-was-timed" },
        { label: "Results", slug: "results" },
        { label: "Limits and corrections", slug: "limits" },
        { label: "Check it yourself", slug: "check" },
      ],
      plugins: [starlightLinksValidator()],
    }),
  ],
});
