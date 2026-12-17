//! Curated registry of official documentation sites + query matcher (ported from the Python prototype).
//! docs_search uses it to jump straight to the official docs domain, then searches inside it.

use regex::Regex;
use std::collections::HashMap;
use std::sync::OnceLock;

pub struct Entry {
    pub canonical: &'static str,
    pub domain: &'static str,
    pub aliases: &'static [&'static str],
}

pub static REGISTRY: &[Entry] = &[
    Entry {
        canonical: "python",
        domain: "docs.python.org",
        aliases: &["python", "пайтон", "питон", "py"],
    },
    Entry {
        canonical: "typescript",
        domain: "typescriptlang.org/docs",
        aliases: &["typescript", "тайпскрипт", "ts"],
    },
    Entry {
        canonical: "javascript",
        domain: "developer.mozilla.org/en-US/docs/Web/JavaScript",
        aliases: &["javascript", "жс", "js"],
    },
    Entry {
        canonical: "golang",
        domain: "go.dev/doc",
        aliases: &["golang", "го", "голанг", "go"],
    },
    Entry {
        canonical: "rust",
        domain: "doc.rust-lang.org",
        aliases: &["rust", "раст", "rustlang"],
    },
    Entry {
        canonical: "java",
        domain: "dev.java",
        aliases: &["java", "джава"],
    },
    Entry {
        canonical: "kotlin",
        domain: "kotlinlang.org/docs",
        aliases: &["kotlin", "котлин"],
    },
    Entry {
        canonical: "swift",
        domain: "docs.swift.org",
        aliases: &["swift", "свифт"],
    },
    Entry {
        canonical: "csharp",
        domain: "learn.microsoft.com/dotnet/csharp",
        aliases: &["csharp", "c#", "dotnet", ".net", "дотнет", "нет"],
    },
    Entry {
        canonical: "php",
        domain: "php.net/docs",
        aliases: &["php", "пхп"],
    },
    Entry {
        canonical: "ruby",
        domain: "ruby-lang.org",
        aliases: &["ruby", "руби"],
    },
    Entry {
        canonical: "dart",
        domain: "dart.dev",
        aliases: &["dart", "дарт"],
    },
    Entry {
        canonical: "bash",
        domain: "gnu.org/software/bash/manual",
        aliases: &["bash", "баш"],
    },
    Entry {
        canonical: "zsh",
        domain: "zsh.org/manual",
        aliases: &["zsh"],
    },
    Entry {
        canonical: "powershell",
        domain: "learn.microsoft.com/powershell",
        aliases: &["powershell"],
    },
    Entry {
        canonical: "react",
        domain: "react.dev",
        aliases: &["react", "реакт"],
    },
    Entry {
        canonical: "nextjs",
        domain: "nextjs.org/docs",
        aliases: &["nextjs", "next.js", "next js", "экст"],
    },
    Entry {
        canonical: "vue",
        domain: "vuejs.org",
        aliases: &["vue", "vuejs", "вью"],
    },
    Entry {
        canonical: "nuxt",
        domain: "nuxt.com/docs",
        aliases: &["nuxt", "нюкс"],
    },
    Entry {
        canonical: "angular",
        domain: "angular.dev",
        aliases: &["angular", "ангуляр"],
    },
    Entry {
        canonical: "svelte",
        domain: "svelte.dev/docs",
        aliases: &["svelte", "свельте"],
    },
    Entry {
        canonical: "sveltekit",
        domain: "kit.svelte.dev",
        aliases: &["sveltekit", "svelte kit"],
    },
    Entry {
        canonical: "solidjs",
        domain: "docs.solidjs.com",
        aliases: &["solidjs", "solid"],
    },
    Entry {
        canonical: "astro",
        domain: "docs.astro.build",
        aliases: &["astro"],
    },
    Entry {
        canonical: "remix",
        domain: "remix.run/docs",
        aliases: &["remix"],
    },
    Entry {
        canonical: "vite",
        domain: "vitejs.org",
        aliases: &["vite", "вите"],
    },
    Entry {
        canonical: "vitepress",
        domain: "vitepress.vuejs.org",
        aliases: &["vitepress"],
    },
    Entry {
        canonical: "docusaurus",
        domain: "docusaurus.io/docs",
        aliases: &["docusaurus"],
    },
    Entry {
        canonical: "gatsby",
        domain: "gatsbyjs.com/docs",
        aliases: &["gatsby"],
    },
    Entry {
        canonical: "hugo",
        domain: "gohugo.io",
        aliases: &["hugo"],
    },
    Entry {
        canonical: "jekyll",
        domain: "jekyllrb.com/docs",
        aliases: &["jekyll"],
    },
    Entry {
        canonical: "eleventy",
        domain: "11ty.dev/docs",
        aliases: &["eleventy", "11ty"],
    },
    Entry {
        canonical: "webpack",
        domain: "webpack.js.org",
        aliases: &["webpack"],
    },
    Entry {
        canonical: "rollup",
        domain: "rollup.js.org",
        aliases: &["rollup"],
    },
    Entry {
        canonical: "esbuild",
        domain: "esbuild.github.io",
        aliases: &["esbuild"],
    },
    Entry {
        canonical: "babel",
        domain: "babeljs.io/docs",
        aliases: &["babel"],
    },
    Entry {
        canonical: "tailwind",
        domain: "tailwindcss.com/docs",
        aliases: &["tailwind", "tailwindcss", "тейлвинд"],
    },
    Entry {
        canonical: "bootstrap",
        domain: "getbootstrap.com/docs",
        aliases: &["bootstrap"],
    },
    Entry {
        canonical: "mui",
        domain: "mui.com",
        aliases: &["mui", "material ui", "material-ui"],
    },
    Entry {
        canonical: "antd",
        domain: "ant.design",
        aliases: &["antd", "ant design"],
    },
    Entry {
        canonical: "chakra",
        domain: "chakra-ui.com/docs",
        aliases: &["chakra"],
    },
    Entry {
        canonical: "threejs",
        domain: "threejs.org/docs",
        aliases: &["threejs", "three.js", "three js"],
    },
    Entry {
        canonical: "phaser",
        domain: "phaser.io",
        aliases: &["phaser"],
    },
    Entry {
        canonical: "jquery",
        domain: "api.jquery.com",
        aliases: &["jquery"],
    },
    Entry {
        canonical: "alpinejs",
        domain: "alpinejs.dev",
        aliases: &["alpinejs"],
    },
    Entry {
        canonical: "htmx",
        domain: "htmx.org",
        aliases: &["htmx"],
    },
    Entry {
        canonical: "nodejs",
        domain: "nodejs.org",
        aliases: &["nodejs", "node.js", "node js", "нода", "ноджс", "node"],
    },
    Entry {
        canonical: "express",
        domain: "expressjs.com",
        aliases: &["express", "экспресс"],
    },
    Entry {
        canonical: "fastify",
        domain: "fastify.dev",
        aliases: &["fastify"],
    },
    Entry {
        canonical: "nestjs",
        domain: "docs.nestjs.com",
        aliases: &["nestjs", "нест"],
    },
    Entry {
        canonical: "koa",
        domain: "koajs.org",
        aliases: &["koa"],
    },
    Entry {
        canonical: "bun",
        domain: "bun.sh/docs",
        aliases: &["bun"],
    },
    Entry {
        canonical: "deno",
        domain: "docs.deno.com",
        aliases: &["deno"],
    },
    Entry {
        canonical: "electron",
        domain: "electronjs.org/docs",
        aliases: &["electron"],
    },
    Entry {
        canonical: "tauri",
        domain: "tauri.app",
        aliases: &["tauri"],
    },
    Entry {
        canonical: "capacitor",
        domain: "capacitorjs.com/docs",
        aliases: &["capacitor"],
    },
    Entry {
        canonical: "expo",
        domain: "docs.expo.dev",
        aliases: &["expo"],
    },
    Entry {
        canonical: "react-native",
        domain: "reactnative.dev",
        aliases: &["react-native", "react native"],
    },
    Entry {
        canonical: "flutter",
        domain: "docs.flutter.dev",
        aliases: &["flutter", "флаттер"],
    },
    Entry {
        canonical: "ionic",
        domain: "ionicframework.com/docs",
        aliases: &["ionic"],
    },
    Entry {
        canonical: "android",
        domain: "developer.android.com",
        aliases: &["android", "андроид"],
    },
    Entry {
        canonical: "apple-dev",
        domain: "developer.apple.com",
        aliases: &["apple", "эпл", "ios", "macos"],
    },
    Entry {
        canonical: "django",
        domain: "docs.djangoproject.com",
        aliases: &["django", "джанго", "данго"],
    },
    Entry {
        canonical: "flask",
        domain: "flask.palletsprojects.com",
        aliases: &["flask", "фласк"],
    },
    Entry {
        canonical: "fastapi",
        domain: "fastapi.tiangolo.com",
        aliases: &["fastapi", "фастапи", "fast api"],
    },
    Entry {
        canonical: "sqlalchemy",
        domain: "sqlalchemy.org",
        aliases: &["sqlalchemy", "sql alchemy"],
    },
    Entry {
        canonical: "pydantic",
        domain: "docs.pydantic.dev",
        aliases: &["pydantic", "пиданстик"],
    },
    Entry {
        canonical: "celery",
        domain: "docs.celeryq.dev",
        aliases: &["celery"],
    },
    Entry {
        canonical: "airflow",
        domain: "airflow.apache.org/docs",
        aliases: &["airflow"],
    },
    Entry {
        canonical: "prefect",
        domain: "docs.prefect.io",
        aliases: &["prefect"],
    },
    Entry {
        canonical: "dagster",
        domain: "docs.dagster.io",
        aliases: &["dagster"],
    },
    Entry {
        canonical: "pandas",
        domain: "pandas.pydata.org/docs",
        aliases: &["pandas", "пандас"],
    },
    Entry {
        canonical: "numpy",
        domain: "numpy.org/doc",
        aliases: &["numpy", "нумпай"],
    },
    Entry {
        canonical: "scipy",
        domain: "docs.scipy.org",
        aliases: &["scipy"],
    },
    Entry {
        canonical: "scikit-learn",
        domain: "scikit-learn.org/stable/documentation.html",
        aliases: &["scikit-learn", "scikit learn", "sklearn"],
    },
    Entry {
        canonical: "matplotlib",
        domain: "matplotlib.org",
        aliases: &["matplotlib"],
    },
    Entry {
        canonical: "polars",
        domain: "pola.rs",
        aliases: &["polars"],
    },
    Entry {
        canonical: "pytorch",
        domain: "pytorch.org/docs",
        aliases: &["pytorch", "питорч", "torch"],
    },
    Entry {
        canonical: "tensorflow",
        domain: "tensorflow.org",
        aliases: &["tensorflow", "тенсорфлоу"],
    },
    Entry {
        canonical: "jax",
        domain: "jax.readthedocs.io",
        aliases: &["jax"],
    },
    Entry {
        canonical: "keras",
        domain: "keras.io",
        aliases: &["keras"],
    },
    Entry {
        canonical: "langchain",
        domain: "python.langchain.com",
        aliases: &["langchain", "лангчейн"],
    },
    Entry {
        canonical: "langgraph",
        domain: "langchain-ai.github.io/langgraph",
        aliases: &["langgraph"],
    },
    Entry {
        canonical: "llamaindex",
        domain: "docs.llamaindex.ai",
        aliases: &["llamaindex", "llama-index", "llama index"],
    },
    Entry {
        canonical: "haystack",
        domain: "docs.haystack.deepset.ai",
        aliases: &["haystack"],
    },
    Entry {
        canonical: "crewai",
        domain: "docs.crewai.com",
        aliases: &["crewai"],
    },
    Entry {
        canonical: "autogen",
        domain: "microsoft.github.io/autogen",
        aliases: &["autogen"],
    },
    Entry {
        canonical: "dspy",
        domain: "dspy.ai",
        aliases: &["dspy"],
    },
    Entry {
        canonical: "gradio",
        domain: "gradio.app/docs",
        aliases: &["gradio", "градио"],
    },
    Entry {
        canonical: "streamlit",
        domain: "docs.streamlit.io",
        aliases: &["streamlit"],
    },
    Entry {
        canonical: "vllm",
        domain: "docs.vllm.ai",
        aliases: &["vllm"],
    },
    Entry {
        canonical: "ollama",
        domain: "ollama.com",
        aliases: &["ollama"],
    },
    Entry {
        canonical: "transformers",
        domain: "huggingface.co/docs/transformers",
        aliases: &["transformers", "трансформеры"],
    },
    Entry {
        canonical: "diffusers",
        domain: "huggingface.co/docs/diffusers",
        aliases: &["diffusers"],
    },
    Entry {
        canonical: "openai",
        domain: "platform.openai.com/docs",
        aliases: &["openai", "open ai"],
    },
    Entry {
        canonical: "anthropic",
        domain: "docs.anthropic.com",
        aliases: &["anthropic", "антропик", "claude"],
    },
    Entry {
        canonical: "gemini",
        domain: "ai.google.dev",
        aliases: &["gemini"],
    },
    Entry {
        canonical: "deepseek",
        domain: "api-docs.deepseek.com",
        aliases: &["deepseek", "дипсик"],
    },
    Entry {
        canonical: "mistral",
        domain: "docs.mistral.ai",
        aliases: &["mistral"],
    },
    Entry {
        canonical: "cohere",
        domain: "docs.cohere.com",
        aliases: &["cohere"],
    },
    Entry {
        canonical: "groq",
        domain: "console.groq.com/docs",
        aliases: &["groq"],
    },
    Entry {
        canonical: "xai",
        domain: "docs.x.ai",
        aliases: &["xai", "grok"],
    },
    Entry {
        canonical: "together-ai",
        domain: "docs.together.ai",
        aliases: &["together ai", "together"],
    },
    Entry {
        canonical: "replicate",
        domain: "docs.replicate.com",
        aliases: &["replicate"],
    },
    Entry {
        canonical: "fireworks-ai",
        domain: "docs.fireworks.ai",
        aliases: &["fireworks ai"],
    },
    Entry {
        canonical: "elevenlabs",
        domain: "elevenlabs.io/docs",
        aliases: &["elevenlabs", "eleven labs"],
    },
    Entry {
        canonical: "deepgram",
        domain: "developers.deepgram.com",
        aliases: &["deepgram"],
    },
    Entry {
        canonical: "postgresql",
        domain: "postgresql.org/docs",
        aliases: &["postgresql", "postgres", "постгрес", "пг", "pgsql"],
    },
    Entry {
        canonical: "mysql",
        domain: "dev.mysql.com/doc",
        aliases: &["mysql"],
    },
    Entry {
        canonical: "mariadb",
        domain: "mariadb.com",
        aliases: &["mariadb"],
    },
    Entry {
        canonical: "mongodb",
        domain: "mongodb.com",
        aliases: &["mongodb", "монго", "mongo"],
    },
    Entry {
        canonical: "redis",
        domain: "redis.io/docs",
        aliases: &["redis", "редис"],
    },
    Entry {
        canonical: "valkey",
        domain: "valkey.io",
        aliases: &["valkey"],
    },
    Entry {
        canonical: "sqlite",
        domain: "sqlite.org",
        aliases: &["sqlite"],
    },
    Entry {
        canonical: "duckdb",
        domain: "duckdb.org/docs",
        aliases: &["duckdb"],
    },
    Entry {
        canonical: "clickhouse",
        domain: "clickhouse.com/docs",
        aliases: &["clickhouse"],
    },
    Entry {
        canonical: "cassandra",
        domain: "cassandra.apache.org",
        aliases: &["cassandra"],
    },
    Entry {
        canonical: "neo4j",
        domain: "neo4j.com/docs",
        aliases: &["neo4j"],
    },
    Entry {
        canonical: "influxdb",
        domain: "docs.influxdata.com/influxdb",
        aliases: &["influxdb", "influx"],
    },
    Entry {
        canonical: "elasticsearch",
        domain: "elastic.co/guide",
        aliases: &["elasticsearch", "эластик"],
    },
    Entry {
        canonical: "opensearch",
        domain: "opensearch.org/docs",
        aliases: &["opensearch"],
    },
    Entry {
        canonical: "trino",
        domain: "trino.io/docs",
        aliases: &["trino"],
    },
    Entry {
        canonical: "supabase",
        domain: "supabase.com/docs",
        aliases: &["supabase"],
    },
    Entry {
        canonical: "firebase",
        domain: "firebase.google.com/docs",
        aliases: &["firebase"],
    },
    Entry {
        canonical: "prisma",
        domain: "prisma.io",
        aliases: &["prisma"],
    },
    Entry {
        canonical: "drizzle",
        domain: "orm.drizzle.team",
        aliases: &["drizzle"],
    },
    Entry {
        canonical: "typeorm",
        domain: "typeorm.io",
        aliases: &["typeorm"],
    },
    Entry {
        canonical: "kafka",
        domain: "kafka.apache.org/documentation",
        aliases: &["kafka", "кафка"],
    },
    Entry {
        canonical: "rabbitmq",
        domain: "rabbitmq.com",
        aliases: &["rabbitmq"],
    },
    Entry {
        canonical: "nats",
        domain: "docs.nats.io",
        aliases: &["nats"],
    },
    Entry {
        canonical: "pulsar",
        domain: "pulsar.apache.org/docs",
        aliases: &["pulsar"],
    },
    Entry {
        canonical: "docker",
        domain: "docs.docker.com",
        aliases: &["docker", "докер"],
    },
    Entry {
        canonical: "kubernetes",
        domain: "kubernetes.io/docs",
        aliases: &["kubernetes", "k8s", "кубернетес", "кубер", "коубернетес"],
    },
    Entry {
        canonical: "helm",
        domain: "helm.sh/docs",
        aliases: &["helm"],
    },
    Entry {
        canonical: "terraform",
        domain: "developer.hashicorp.com/terraform",
        aliases: &["terraform"],
    },
    Entry {
        canonical: "vault",
        domain: "developer.hashicorp.com/vault",
        aliases: &["vault", "hashicorp vault"],
    },
    Entry {
        canonical: "ansible",
        domain: "docs.ansible.com",
        aliases: &["ansible"],
    },
    Entry {
        canonical: "prometheus",
        domain: "prometheus.io/docs",
        aliases: &["prometheus"],
    },
    Entry {
        canonical: "grafana",
        domain: "grafana.com/docs",
        aliases: &["grafana"],
    },
    Entry {
        canonical: "traefik",
        domain: "doc.traefik.io",
        aliases: &["traefik"],
    },
    Entry {
        canonical: "nginx",
        domain: "nginx.org",
        aliases: &["nginx"],
    },
    Entry {
        canonical: "caddy",
        domain: "caddyserver.com/docs",
        aliases: &["caddy"],
    },
    Entry {
        canonical: "haproxy",
        domain: "haproxy.com/docs",
        aliases: &["haproxy"],
    },
    Entry {
        canonical: "envoy",
        domain: "envoyproxy.io/docs",
        aliases: &["envoy"],
    },
    Entry {
        canonical: "istio",
        domain: "istio.io/docs",
        aliases: &["istio"],
    },
    Entry {
        canonical: "argocd",
        domain: "argoproj.io/docs",
        aliases: &["argocd", "argo cd", "argo"],
    },
    Entry {
        canonical: "fluxcd",
        domain: "fluxcd.io/docs",
        aliases: &["fluxcd", "flux cd"],
    },
    Entry {
        canonical: "jenkins",
        domain: "jenkins.io/documentation",
        aliases: &["jenkins"],
    },
    Entry {
        canonical: "github",
        domain: "docs.github.com",
        aliases: &["github", "гитхаб"],
    },
    Entry {
        canonical: "github-actions",
        domain: "docs.github.com/actions",
        aliases: &["github actions"],
    },
    Entry {
        canonical: "gitlab",
        domain: "docs.gitlab.com",
        aliases: &["gitlab"],
    },
    Entry {
        canonical: "gitea",
        domain: "docs.gitea.com",
        aliases: &["gitea"],
    },
    Entry {
        canonical: "git",
        domain: "git-scm.com/doc",
        aliases: &["git", "гит"],
    },
    Entry {
        canonical: "vscode",
        domain: "code.visualstudio.com/docs",
        aliases: &["vscode", "vs code", "visual studio code"],
    },
    Entry {
        canonical: "neovim",
        domain: "neovim.io/documentation",
        aliases: &["neovim", "nvim"],
    },
    Entry {
        canonical: "helix-editor",
        domain: "docs.helix-editor.com",
        aliases: &["helix"],
    },
    Entry {
        canonical: "zed",
        domain: "zed.dev",
        aliases: &["zed"],
    },
    Entry {
        canonical: "jetbrains-idea",
        domain: "jetbrains.com/help/idea",
        aliases: &["intellij", "идея"],
    },
    Entry {
        canonical: "pycharm",
        domain: "jetbrains.com/help/pycharm",
        aliases: &["pycharm"],
    },
    Entry {
        canonical: "aws",
        domain: "docs.aws.amazon.com",
        aliases: &["aws", "амазон"],
    },
    Entry {
        canonical: "gcp",
        domain: "cloud.google.com/docs",
        aliases: &["gcp", "google cloud"],
    },
    Entry {
        canonical: "azure",
        domain: "learn.microsoft.com/azure",
        aliases: &["azure", "азур"],
    },
    Entry {
        canonical: "yandex-cloud",
        domain: "yandex.cloud/docs",
        aliases: &["yandex cloud", "яндекс облако", "ya cloud"],
    },
    Entry {
        canonical: "vercel",
        domain: "vercel.com/docs",
        aliases: &["vercel"],
    },
    Entry {
        canonical: "netlify",
        domain: "docs.netlify.com",
        aliases: &["netlify"],
    },
    Entry {
        canonical: "cloudflare",
        domain: "developers.cloudflare.com",
        aliases: &["cloudflare"],
    },
    Entry {
        canonical: "digitalocean",
        domain: "docs.digitalocean.com",
        aliases: &["digitalocean", "digital ocean"],
    },
    Entry {
        canonical: "fly-io",
        domain: "fly.io/docs",
        aliases: &["fly.io", "flyio"],
    },
    Entry {
        canonical: "render",
        domain: "render.com/docs",
        aliases: &["render"],
    },
    Entry {
        canonical: "heroku",
        domain: "devcenter.heroku.com",
        aliases: &["heroku"],
    },
    Entry {
        canonical: "wildberries",
        domain: "dev.wildberries.ru",
        aliases: &["wildberries", "вб", "вайлдберриз"],
    },
    Entry {
        canonical: "ozon",
        domain: "docs.ozon.ru",
        aliases: &["ozon", "озон"],
    },
    Entry {
        canonical: "yookassa",
        domain: "docs.yookassa.ru",
        aliases: &["yookassa", "юкасса", "yukassa"],
    },
    Entry {
        canonical: "tbank",
        domain: "dev.tbank.ru",
        aliases: &["tbank", "tinkoff", "тинькофф", "т-банк"],
    },
    Entry {
        canonical: "sber-dev",
        domain: "developer.sberbank.ru",
        aliases: &["sberbank", "сбер", "сбербанк"],
    },
    Entry {
        canonical: "vk",
        domain: "dev.vk.com",
        aliases: &["vk", "вконтакте", "вк"],
    },
    Entry {
        canonical: "telegram-bots",
        domain: "core.telegram.org/bots/api",
        aliases: &[
            "telegram",
            "телеграм",
            "telegram bot",
            "телеграм бот",
            "bot api",
        ],
    },
    Entry {
        canonical: "aiogram",
        domain: "aiogram.io",
        aliases: &["aiogram", "аиограм"],
    },
    Entry {
        canonical: "gramm-y",
        domain: "grammjs.org",
        aliases: &["grammy", "gramm y", "грамм"],
    },
    Entry {
        canonical: "python-telegram-bot",
        domain: "python-telegram-bot.org",
        aliases: &["python-telegram-bot", "python telegram bot", "ptb"],
    },
    Entry {
        canonical: "discord",
        domain: "discord.com/developers/docs",
        aliases: &["discord", "дискорд"],
    },
    Entry {
        canonical: "stripe",
        domain: "docs.stripe.com",
        aliases: &["stripe", "стрип"],
    },
    Entry {
        canonical: "bitrix",
        domain: "dev.1c-bitrix.ru",
        aliases: &["битрикс", "bitrix", "1c-битрикс"],
    },
    Entry {
        canonical: "wordpress",
        domain: "wordpress.org/documentation",
        aliases: &["wordpress", "вордпресс"],
    },
    Entry {
        canonical: "curl",
        domain: "curl.se/docs",
        aliases: &["curl"],
    },
    Entry {
        canonical: "openssl",
        domain: "docs.openssl.org",
        aliases: &["openssl"],
    },
    Entry {
        canonical: "minio",
        domain: "min.io/docs",
        aliases: &["minio"],
    },
    Entry {
        canonical: "opentelemetry",
        domain: "opentelemetry.io/docs",
        aliases: &["opentelemetry", "otel"],
    },
    Entry {
        canonical: "sentry",
        domain: "docs.sentry.io",
        aliases: &["sentry"],
    },
    Entry {
        canonical: "datadog",
        domain: "docs.datadoghq.com",
        aliases: &["datadog"],
    },
    Entry {
        canonical: "dbt",
        domain: "docs.getdbt.com",
        aliases: &["dbt"],
    },
    Entry {
        canonical: "dvc",
        domain: "dvc.org/doc",
        aliases: &["dvc"],
    },
    Entry {
        canonical: "ray",
        domain: "docs.ray.io",
        aliases: &["ray"],
    },
    Entry {
        canonical: "dask",
        domain: "docs.dask.org",
        aliases: &["dask"],
    },
    Entry {
        canonical: "spark",
        domain: "spark.apache.org/docs",
        aliases: &["spark", "спарк"],
    },
    Entry {
        canonical: "flink",
        domain: "nightlies.apache.org/flink",
        aliases: &["flink"],
    },
    Entry {
        canonical: "arrow",
        domain: "arrow.apache.org/docs",
        aliases: &["arrow", "apache arrow"],
    },
    Entry {
        canonical: "xarray",
        domain: "docs.xarray.dev",
        aliases: &["xarray"],
    },
    Entry {
        canonical: "delta-lake",
        domain: "delta.io",
        aliases: &["delta lake", "deltalake"],
    },
    Entry {
        canonical: "iceberg",
        domain: "iceberg.apache.org/docs",
        aliases: &["iceberg"],
    },
    Entry {
        canonical: "metabase",
        domain: "metabase.com/docs",
        aliases: &["metabase"],
    },
    Entry {
        canonical: "superset",
        domain: "superset.apache.org",
        aliases: &["superset"],
    },
    Entry {
        canonical: "wandb",
        domain: "docs.wandb.ai",
        aliases: &["wandb", "weights and biases", "weights & biases"],
    },
    Entry {
        canonical: "mlflow",
        domain: "mlflow.org/docs",
        aliases: &["mlflow"],
    },
    Entry {
        canonical: "kubeflow",
        domain: "kubeflow.org/docs",
        aliases: &["kubeflow"],
    },
    Entry {
        canonical: "sagemaker",
        domain: "docs.aws.amazon.com/sagemaker",
        aliases: &["sagemaker"],
    },
    Entry {
        canonical: "bedrock",
        domain: "docs.aws.amazon.com/bedrock",
        aliases: &["bedrock"],
    },
    Entry {
        canonical: "vertex-ai",
        domain: "cloud.google.com/vertex-ai/docs",
        aliases: &["vertex ai", "vertex-ai", "vertex"],
    },
    Entry {
        canonical: "databricks",
        domain: "docs.databricks.com",
        aliases: &["databricks"],
    },
    Entry {
        canonical: "snowflake",
        domain: "docs.snowflake.com",
        aliases: &["snowflake"],
    },
    Entry {
        canonical: "bigquery",
        domain: "cloud.google.com/bigquery/docs",
        aliases: &["bigquery"],
    },
    Entry {
        canonical: "unity",
        domain: "docs.unity.com",
        aliases: &["unity", "юнити"],
    },
    Entry {
        canonical: "unreal",
        domain: "dev.epicgames.com/documentation",
        aliases: &["unreal", "анриал"],
    },
    Entry {
        canonical: "godot",
        domain: "docs.godotengine.org",
        aliases: &["godot", "году"],
    },
    Entry {
        canonical: "linux-kernel",
        domain: "kernel.org/doc",
        aliases: &["linux kernel", "kernel"],
    },
    Entry {
        canonical: "debian",
        domain: "debian.org/doc",
        aliases: &["debian"],
    },
    Entry {
        canonical: "ubuntu",
        domain: "help.ubuntu.com",
        aliases: &["ubuntu", "убунту"],
    },
    Entry {
        canonical: "arch-linux",
        domain: "wiki.archlinux.org",
        aliases: &["arch linux", "archlinux", "арч"],
    },
    Entry {
        canonical: "fedora",
        domain: "docs.fedoraproject.org",
        aliases: &["fedora", "федора"],
    },
    Entry {
        canonical: "redhat",
        domain: "docs.redhat.com",
        aliases: &["red hat", "redhat", "rhel", "редхат"],
    },
    Entry {
        canonical: "nixos",
        domain: "nixos.org",
        aliases: &["nixos", "nix"],
    },
    Entry {
        canonical: "home-assistant",
        domain: "home-assistant.io/docs",
        aliases: &["home assistant", "home-assistant", "homeassistant"],
    },
    Entry {
        canonical: "esphome",
        domain: "esphome.io",
        aliases: &["esphome"],
    },
    Entry {
        canonical: "n8n",
        domain: "docs.n8n.io",
        aliases: &["n8n"],
    },
    Entry {
        canonical: "node-red",
        domain: "nodered.org/docs",
        aliases: &["node-red", "nodered"],
    },
    Entry {
        canonical: "keycloak",
        domain: "keycloak.org",
        aliases: &["keycloak"],
    },
    Entry {
        canonical: "auth0",
        domain: "auth0.com/docs",
        aliases: &["auth0"],
    },
    Entry {
        canonical: "authentik",
        domain: "docs.goauthentik.io",
        aliases: &["authentik"],
    },
    Entry {
        canonical: "ory",
        domain: "ory.sh/docs",
        aliases: &["ory"],
    },
    Entry {
        canonical: "trivy",
        domain: "trivy.dev",
        aliases: &["trivy"],
    },
    Entry {
        canonical: "opa",
        domain: "openpolicyagent.org/docs",
        aliases: &["opa", "open policy agent"],
    },
    Entry {
        canonical: "falco",
        domain: "falco.org/docs",
        aliases: &["falco"],
    },
    Entry {
        canonical: "kyverno",
        domain: "kyverno.io/docs",
        aliases: &["kyverno"],
    },
    Entry {
        canonical: "loki",
        domain: "grafana.com/docs/loki",
        aliases: &["loki"],
    },
    Entry {
        canonical: "victoriametrics",
        domain: "docs.victoriametrics.com",
        aliases: &["victoriametrics"],
    },
    Entry {
        canonical: "zabbix",
        domain: "zabbix.com",
        aliases: &["zabbix"],
    },
    Entry {
        canonical: "netdata",
        domain: "learn.netdata.cloud",
        aliases: &["netdata"],
    },
    Entry {
        canonical: "tailscale",
        domain: "tailscale.com/kb",
        aliases: &["tailscale"],
    },
    Entry {
        canonical: "wireguard",
        domain: "wireguard.com",
        aliases: &["wireguard"],
    },
    Entry {
        canonical: "letsencrypt",
        domain: "letsencrypt.org/docs",
        aliases: &["letsencrypt", "lets encrypt"],
    },
    Entry {
        canonical: "certbot",
        domain: "certbot.eff.org",
        aliases: &["certbot"],
    },
    Entry {
        canonical: "cryptography",
        domain: "cryptography.io",
        aliases: &["cryptography"],
    },
    Entry {
        canonical: "grpc",
        domain: "grpc.io/docs",
        aliases: &["grpc"],
    },
    Entry {
        canonical: "graphql",
        domain: "graphql.org",
        aliases: &["graphql"],
    },
    Entry {
        canonical: "protobuf",
        domain: "protobuf.dev",
        aliases: &["protobuf", "proto"],
    },
    Entry {
        canonical: "oauth",
        domain: "oauth.net",
        aliases: &["oauth"],
    },
    Entry {
        canonical: "solidity",
        domain: "docs.soliditylang.org",
        aliases: &["solidity"],
    },
    Entry {
        canonical: "hardhat",
        domain: "hardhat.org",
        aliases: &["hardhat"],
    },
    Entry {
        canonical: "foundry",
        domain: "getfoundry.org",
        aliases: &["foundry"],
    },
    Entry {
        canonical: "ethers",
        domain: "docs.ethers.org",
        aliases: &["ethers"],
    },
    Entry {
        canonical: "viem",
        domain: "viem.sh",
        aliases: &["viem"],
    },
    Entry {
        canonical: "wagmi",
        domain: "wagmi.sh",
        aliases: &["wagmi"],
    },
    Entry {
        canonical: "ton",
        domain: "ton.org",
        aliases: &["ton", "the open network"],
    },
    Entry {
        canonical: "solana",
        domain: "solana.com",
        aliases: &["solana"],
    },
    Entry {
        canonical: "ethereum",
        domain: "ethereum.org",
        aliases: &["ethereum", "эфириум"],
    },
    Entry {
        canonical: "pytest",
        domain: "docs.pytest.org",
        aliases: &["pytest"],
    },
    Entry {
        canonical: "jest",
        domain: "jestjs.io",
        aliases: &["jest"],
    },
    Entry {
        canonical: "vitest",
        domain: "vitest.dev",
        aliases: &["vitest"],
    },
    Entry {
        canonical: "playwright",
        domain: "playwright.dev/docs",
        aliases: &["playwright"],
    },
    Entry {
        canonical: "cypress",
        domain: "cypress.io",
        aliases: &["cypress"],
    },
    Entry {
        canonical: "selenium",
        domain: "selenium.dev/documentation",
        aliases: &["selenium"],
    },
    Entry {
        canonical: "locust",
        domain: "docs.locust.io",
        aliases: &["locust"],
    },
    Entry {
        canonical: "k6",
        domain: "k6.io/docs",
        aliases: &["k6"],
    },
    Entry {
        canonical: "sphinx",
        domain: "sphinx-doc.org",
        aliases: &["sphinx"],
    },
    Entry {
        canonical: "mkdocs",
        domain: "mkdocs.org",
        aliases: &["mkdocs"],
    },
    Entry {
        canonical: "mkdocs-material",
        domain: "squidfunk.github.io/mkdocs-material",
        aliases: &["mkdocs material", "mkdocs-material"],
    },
    Entry {
        canonical: "antora",
        domain: "docs.antora.org",
        aliases: &["antora"],
    },
    Entry {
        canonical: "mdbook",
        domain: "rust-lang.github.io/mdBook",
        aliases: &["mdbook"],
    },
    Entry {
        canonical: "gitbook",
        domain: "devdocs.gitbook.com",
        aliases: &["gitbook"],
    },
    Entry {
        canonical: "readthedocs",
        domain: "docs.readthedocs.io",
        aliases: &["readthedocs", "read the docs", "rtd"],
    },
    Entry {
        canonical: "meilisearch",
        domain: "meilisearch.org",
        aliases: &["meilisearch"],
    },
    Entry {
        canonical: "typesense",
        domain: "typesense.org",
        aliases: &["typesense"],
    },
    Entry {
        canonical: "solr",
        domain: "solr.apache.org",
        aliases: &["solr"],
    },
    Entry {
        canonical: "shopify",
        domain: "shopify.dev/docs",
        aliases: &["shopify"],
    },
    Entry {
        canonical: "woocommerce",
        domain: "woocommerce.com/docs",
        aliases: &["woocommerce"],
    },
    Entry {
        canonical: "strapi",
        domain: "docs.strapi.io",
        aliases: &["strapi"],
    },
    Entry {
        canonical: "directus",
        domain: "directus.io/docs",
        aliases: &["directus"],
    },
    Entry {
        canonical: "ghost",
        domain: "ghost.org/docs",
        aliases: &["ghost"],
    },
    Entry {
        canonical: "medusa",
        domain: "docs.medusajs.com",
        aliases: &["medusa"],
    },
    Entry {
        canonical: "contentful",
        domain: "contentful.com/docs",
        aliases: &["contentful"],
    },
    Entry {
        canonical: "sanity",
        domain: "sanity.io/docs",
        aliases: &["sanity"],
    },
    Entry {
        canonical: "podman",
        domain: "podman.io",
        aliases: &["podman"],
    },
    Entry {
        canonical: "k3s",
        domain: "docs.k3s.io",
        aliases: &["k3s"],
    },
    Entry {
        canonical: "flatpak",
        domain: "docs.flatpak.org",
        aliases: &["flatpak"],
    },
    Entry {
        canonical: "homebrew",
        domain: "docs.brew.sh",
        aliases: &["homebrew", "brew"],
    },
    Entry {
        canonical: "systemd",
        domain: "freedesktop.org/software/systemd",
        aliases: &["systemd"],
    },
    Entry {
        canonical: "proxmox",
        domain: "pve.proxmox.com",
        aliases: &["proxmox"],
    },
];

fn alias_map() -> &'static HashMap<&'static str, (&'static str, &'static str)> {
    static MAP: OnceLock<HashMap<&'static str, (&'static str, &'static str)>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::new();
        for entry in REGISTRY {
            map.insert(entry.canonical, (entry.canonical, entry.domain));
            for alias in entry.aliases {
                map.insert(alias, (entry.canonical, entry.domain));
            }
        }
        map
    })
}

fn normalize(query: &str) -> String {
    let lowered = query.to_lowercase().replace('-', " ");
    lowered.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[0-9a-zA-Zа-яА-ЯёЁ#]+").expect("token regex"))
}

fn is_alias_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || ('а'..='я').contains(&c) || c == 'ё'
}

/// Word-boundary substring check (Rust `regex` has no look-around):
/// equivalent to Python's `(?<![0-9a-zа-яё])alias(?![0-9a-zа-яё])`.
fn contains_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut offset = 0;
    while let Some(pos) = haystack[offset..].find(needle) {
        let start = offset + pos;
        let end = start + needle.len();
        let before_ok = haystack[..start]
            .chars()
            .next_back()
            .map(|c| !is_alias_word_char(c))
            .unwrap_or(true);
        let after_ok = haystack[end..]
            .chars()
            .next()
            .map(|c| !is_alias_word_char(c))
            .unwrap_or(true);
        if before_ok && after_ok {
            return true;
        }
        offset = end;
    }
    false
}

/// Match a query to a registry entry.
///
/// Returns `(canonical, domain, matched_alias)`. Exact token matches are
/// preferred over substring matches; the longest match wins.
pub fn lookup(query: &str) -> Option<(&'static str, &'static str, String)> {
    let normalized = normalize(query);
    let lowered_tokens: std::collections::HashSet<String> = token_re()
        .find_iter(query)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    let mut best: Option<(usize, &'static str, &'static str, String)> = None;
    for (alias, (canonical, domain)) in alias_map() {
        let alias_str: &str = alias;
        let alias_len = alias_str.chars().count();
        let mut score: Option<usize> = None;
        if alias_str.contains(' ') {
            if contains_bounded(&normalized, alias_str) {
                score = Some(alias_len * 2);
            }
        } else if lowered_tokens.contains(alias_str) {
            score = Some(alias_len * 2 + 1);
        } else if alias_len >= 5 && contains_bounded(&normalized, alias_str) {
            score = Some(alias_len);
        }
        if let Some(score) = score {
            let replace = match &best {
                Some((current, _, _, _)) => score > *current,
                None => true,
            };
            if replace {
                best = Some((score, canonical, domain, alias_str.to_string()));
            }
        }
    }
    best.map(|(_, canonical, domain, alias)| (canonical, domain, alias))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_alias_wins() {
        let hit = lookup("rust tokio").expect("rust entry");
        assert_eq!(hit.0, "rust");
    }

    #[test]
    fn russian_alias() {
        let hit = lookup("как работает питон").expect("python entry");
        assert_eq!(hit.0, "python");
    }

    #[test]
    fn unknown_returns_none() {
        assert!(lookup("zqxjv completely unknown topic").is_none());
    }

    #[test]
    fn multiword_alias_matches() {
        let hit = lookup("how to configure svelte kit routing").expect("sveltekit entry");
        assert_eq!(hit.0, "sveltekit");
    }

    #[test]
    fn bounded_substring_alias_matches() {
        let hit = lookup("tailwindcss setup guide").expect("tailwind entry");
        assert_eq!(hit.0, "tailwind");
    }
}
