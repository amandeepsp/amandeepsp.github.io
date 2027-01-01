import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readdir, readFile, stat } from "node:fs/promises";
import path from "node:path";
import test from "node:test";

import YAML from "yaml";

const ROOT = path.resolve(import.meta.dirname, "..");
process.env.FONTCONFIG_FILE = path.join(ROOT, "scripts/fonts/fontconfig.conf");
const sharp = (await import("sharp")).default;
const DIST = path.join(ROOT, "dist");
const CONTENT = path.join(ROOT, "src/content/blog");
const SITE = "https://blog.amandeeps.net";
const PUBLISHED_IDS = [
    "clojure-aoc21",
    "fs-watcher",
    "high-dims",
    "hnsw",
    "layout-algebra",
    "making-ml-models-smaller",
    "nvfp4-blackwell-gemv",
    "power-of-2",
    "spec-decode"
];

async function filesUnder(directory) {
    const entries = await readdir(directory, { withFileTypes: true });
    const files = await Promise.all(
        entries.map(async (entry) => {
            const absolute = path.join(directory, entry.name);
            return entry.isDirectory() ? filesUnder(absolute) : [absolute];
        })
    );
    return files.flat();
}

function frontmatter(source) {
    const match = source.match(/^---\s*\n([\s\S]*?)\n---(?:\s*\n|$)/);
    assert.ok(match, "content file is missing YAML frontmatter");
    return YAML.parse(match[1]);
}

function contentId(file) {
    const relative = path.relative(CONTENT, file).replaceAll(path.sep, "/");
    return relative.replace(/\.(md|mdx)$/, "").replace(/\/index$/, "");
}

async function contentEntries() {
    const files = (await filesUnder(CONTENT)).filter((file) => /\.mdx?$/.test(file));
    return Promise.all(
        files.map(async (file) => ({
            id: contentId(file),
            data: frontmatter(await readFile(file, "utf8"))
        }))
    );
}

function pageUrl(htmlFile) {
    const relative = path.relative(DIST, htmlFile).replaceAll(path.sep, "/");
    if (relative === "index.html") return `${SITE}/`;
    if (relative.endsWith("/index.html")) return `${SITE}/${relative.slice(0, -10)}`;
    return `${SITE}/${relative}`;
}

async function exists(file) {
    try {
        return (await stat(file)).isFile();
    } catch {
        return false;
    }
}

async function resolvesFrom(reference, fromUrl) {
    if (!reference || reference.startsWith("#") || /^(?:data|mailto|tel|javascript):/i.test(reference)) {
        return true;
    }

    let url;
    try {
        url = new URL(reference, fromUrl);
    } catch {
        return false;
    }
    if (url.origin !== SITE) return true;

    const decodedPath = decodeURIComponent(url.pathname);
    const relative = decodedPath.replace(/^\/+/, "");
    const candidates = decodedPath.endsWith("/")
        ? [path.join(DIST, relative, "index.html")]
        : [path.join(DIST, relative)];
    return (await Promise.all(candidates.map(exists))).some(Boolean);
}

function attributeValues(html, attribute) {
    return [...html.matchAll(new RegExp(`\\b${attribute}=["']([^"']+)["']`, "gi"))].map((match) => match[1]);
}

test("generated routes preserve every published post, tag, redirect, and index", async () => {
    const entries = await contentEntries();
    const published = entries.filter(({ data }) => !data.draft);
    assert.deepEqual(
        entries.map(({ id }) => id).sort(),
        PUBLISHED_IDS,
        "draft content should not live in the site repository"
    );
    assert.deepEqual(published.map(({ id }) => id).sort(), PUBLISHED_IDS, "published post IDs changed");
    assert.deepEqual(
        entries.filter(({ data }) => data.series).map(({ id, data }) => ({ id, series: data.series })),
        [],
        "series assignments changed"
    );

    const tags = [...new Set(published.flatMap(({ data }) => data.tags ?? []))].sort();
    const expected = new Set([
        "404.html",
        "googlef553d0f039737bb4.html",
        "index.html",
        "blog/index.html",
        "contact-me/index.html",
        "tags/index.html",
        "making-models-smaller-1/index.html",
        "ml-model-compression-part1/index.html",
        ...PUBLISHED_IDS.map((id) => `${id}/index.html`),
        ...PUBLISHED_IDS.map((id) => `og/${id}/index.html`),
        ...tags.map((tag) => `tags/${tag}/index.html`)
    ]);
    const actual = new Set(
        (await filesUnder(DIST))
            .filter((file) => file.endsWith(".html"))
            .map((file) => path.relative(DIST, file).replaceAll(path.sep, "/"))
    );
    assert.deepEqual([...actual].sort(), [...expected].sort(), "generated HTML route inventory changed");

    const reserved = ["blog", "og", "tags", "contact-me", "making-models-smaller-1", "ml-model-compression-part1"];
    for (const id of PUBLISHED_IDS) assert.ok(!reserved.includes(id), `${id} collides with a top-level route`);

    // Posts moved from /blog/<id>/ to /<id>/; Cloudflare Pages 301s each old URL explicitly.
    const redirects = (await readFile(path.join(DIST, "_redirects"), "utf8"))
        .split("\n")
        .filter((line) => line.startsWith("/blog/"))
        .sort();
    const expectedRedirects = PUBLISHED_IDS.flatMap((id) => [`/blog/${id}/ /${id}/ 301`, `/blog/${id} /${id}/ 301`]);
    assert.deepEqual(redirects, expectedRedirects.sort(), "old /blog/<id>/ redirects changed");
});

test("all internal links, images, styles, and scripts resolve without directory redirects", async () => {
    const htmlFiles = (await filesUnder(DIST)).filter((file) => file.endsWith(".html"));
    const broken = [];
    for (const file of htmlFiles) {
        const html = await readFile(file, "utf8");
        const references = [...attributeValues(html, "href"), ...attributeValues(html, "src")];
        for (const srcset of attributeValues(html, "srcset")) {
            references.push(...srcset.split(",").map((candidate) => candidate.trim().split(/\s+/)[0]));
        }
        for (const reference of references) {
            if (!(await resolvesFrom(reference, pageUrl(file)))) {
                broken.push(`${path.relative(DIST, file)} -> ${reference}`);
            }
        }
    }
    assert.deepEqual(broken, []);
});

test("email addresses are absent from generated HTML", async () => {
    const protectedAddresses = [
        ["amandeepspdhr", "gmail.com"].join("@"),
        ["amandeepsp", "gmail.com"].join("@"),
        ["hi", "amandeeps.net"].join("@")
    ];
    const htmlFiles = (await filesUnder(DIST)).filter((file) => file.endsWith(".html"));

    for (const file of htmlFiles) {
        const html = await readFile(file, "utf8");
        for (const address of protectedAddresses) {
            assert.doesNotMatch(
                html,
                new RegExp(address, "i"),
                `${path.relative(DIST, file)} exposes an email address`
            );
        }
    }

    const contactPage = await readFile(path.join(DIST, "contact-me", "index.html"), "utf8");
    assert.match(contactPage, /data-contact-email/);
    assert.doesNotMatch(contactPage, /href=["']mailto:/i);
});

// Cloudflare Pages injects the Web Analytics beacon at the edge; a beacon in the build would count every visit twice.
test("built pages leave the Cloudflare Web Analytics beacon to Cloudflare Pages", async () => {
    const htmlFiles = (await filesUnder(DIST)).filter((file) => file.endsWith(".html"));
    assert.ok(htmlFiles.length > 0);

    for (const file of htmlFiles) {
        const html = await readFile(file, "utf8");
        assert.doesNotMatch(html, /cloudflareinsights|data-cf-beacon/, `${path.relative(DIST, file)} has a beacon`);
    }
});

// A linked stylesheet blocks the first paint on an extra request that competes with the preloaded fonts.
test("pages inline their styles so no stylesheet request blocks the first paint", async () => {
    const pages = ["index.html", "blog/index.html", "spec-decode/index.html"];
    for (const page of pages) {
        const html = await readFile(path.join(DIST, page), "utf8");
        const head = html.slice(0, html.indexOf("</head>"));
        assert.doesNotMatch(html, /<link\b[^>]*rel=["']?stylesheet/i, `${page} links a render-blocking stylesheet`);

        const styles = [...head.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/g)].map((match) => match[1]).join("\n");
        assert.match(styles, /\.site-shell\b/, `${page} is missing the site styles`);

        const assets = [...styles.matchAll(/url\(["']?([^"')]+)["']?\)/g)].map((match) => match[1]);
        assert.ok(assets.length > 0, `${page} has no font URLs`);
        for (const asset of assets) {
            assert.ok(await resolvesFrom(asset, pageUrl(path.join(DIST, page))), `${page}: ${asset} does not resolve`);
        }
    }
});

test("published posts have canonical URLs and one deterministic social card", async () => {
    const cards = (await readdir(path.join(DIST, "og"))).filter((file) => file.endsWith(".png")).sort();
    assert.deepEqual(cards, PUBLISHED_IDS.map((id) => `${id}.png`).sort());

    for (const id of PUBLISHED_IDS) {
        const html = await readFile(path.join(DIST, id, "index.html"), "utf8");
        assert.match(html, new RegExp(`<link rel="canonical" href="${SITE}/${id}/"`));
        const png = await readFile(path.join(DIST, "og", `${id}.png`));
        const version = createHash("sha256").update(png).digest("hex").slice(0, 16);
        for (const property of ["og:image", "twitter:image"]) {
            const source = html.match(new RegExp(`<meta property="${property}" content="([^"]+)"`))?.[1];
            assert.equal(source, `${SITE}/og/${id}.png?v=${version}`);
            assert.ok(await resolvesFrom(source, pageUrl(path.join(DIST, id, "index.html"))));
        }
        assert.match(html, /<meta property="og:image:width" content="1200"/);
        assert.match(html, /<meta property="og:image:height" content="600"/);
        assert.equal(await exists(path.join(DIST, "og", id, "index.html")), true);

        const metadata = await sharp(path.join(DIST, "og", `${id}.png`)).metadata();
        assert.equal(metadata.width, 1200);
        assert.equal(metadata.height, 600);
        assert.equal(metadata.format, "png");

        // Text must wrap before reaching either edge, not be clipped by the PNG canvas.
        for (const left of [0, 1140]) {
            const pixels = await sharp(path.join(DIST, "og", `${id}.png`))
                .extract({ left, top: 110, width: 60, height: 410 })
                .removeAlpha()
                .raw()
                .toBuffer();
            for (let offset = 0; offset < pixels.length; offset += 3) {
                assert.deepEqual(
                    [...pixels.subarray(offset, offset + 3)],
                    [242, 241, 236],
                    `${id}: social card text enters the ${left ? "right" : "left"} safe margin`
                );
            }
        }
    }
});

test("social cards keep the bottom overlay area empty and include the red seal", async () => {
    for (const id of PUBLISHED_IDS) {
        const image = sharp(path.join(DIST, "og", `${id}.png`));
        const seal = await image
            .clone()
            .extract({ left: 1040, top: 432, width: 88, height: 88 })
            .removeAlpha()
            .raw()
            .toBuffer();
        assert.ok(
            seal.some((channel, index) => index % 3 === 0 && channel > seal[index + 1] * 2 && channel > 60),
            `${id}: red seal is missing from the safe area`
        );

        const footer = await image
            .clone()
            .extract({ left: 0, top: 520, width: 1200, height: 80 })
            .removeAlpha()
            .raw()
            .toBuffer();
        assert.ok(
            footer.every((channel, index) => channel === [242, 241, 236][index % 3]),
            `${id}: content enters the bottom overlay area`
        );
    }
});

test("Astro renders noindex social pages with the article title and reading time", async () => {
    assert.equal(await exists(path.join(DIST, "og/posts.json")), false);
    for (const id of PUBLISHED_IDS) {
        const html = await readFile(path.join(DIST, id, "index.html"), "utf8");
        const card = await readFile(path.join(DIST, "og", id, "index.html"), "utf8");
        const title = card.match(/<h1\b[^>]*>(.*?)<\/h1>/s)?.[1];
        const time = card.match(/class="reading-time"[^>]*>(.*?)<\/p>/s)?.[1];
        assert.ok(title && html.includes(title), `${id}: title differs from article`);
        assert.ok(time && html.includes(time), `${id}: reading time differs from article`);
        assert.match(card, /<meta name="robots" content="noindex, nofollow"/);
    }
});

test("RSS is a summary feed with every published post", async () => {
    const rss = await readFile(path.join(DIST, "rss.xml"), "utf8");
    const items = [...rss.matchAll(/<item>([\s\S]*?)<\/item>/g)].map((match) => match[1]);
    const entries = await contentEntries();
    assert.equal(items.length, PUBLISHED_IDS.length);
    assert.doesNotMatch(rss, /<content:encoded/i);

    for (const id of PUBLISHED_IDS) {
        const item = items.find((candidate) => candidate.includes(`${SITE}/${id}/`));
        const entry = entries.find((candidate) => candidate.id === id);
        const summary = entry?.data.excerpt ?? entry?.data.seo?.description ?? entry?.data.subTitle;
        assert.ok(item, `RSS entry missing for ${id}`);
        assert.match(item, /<title>.+<\/title>/s);
        assert.match(item, /<pubDate>.+<\/pubDate>/s);
        if (summary) assert.match(item, /<description>.+<\/description>/s);
        else assert.doesNotMatch(item, /<description>/s);
    }
});

test("sitemap URLs resolve and include all posts and tags", async () => {
    const sitemap = await readFile(path.join(DIST, "sitemap-0.xml"), "utf8");
    const urls = [...sitemap.matchAll(/<loc>(.*?)<\/loc>/g)].map((match) => match[1]);
    assert.ok(
        urls.every((url) => !new URL(url).pathname.startsWith("/og/")),
        "OG pages appear in sitemap"
    );
    const entries = await contentEntries();
    const tags = [...new Set(entries.filter(({ data }) => !data.draft).flatMap(({ data }) => data.tags ?? []))];
    for (const expected of [
        `${SITE}/`,
        `${SITE}/blog/`,
        `${SITE}/tags/`,
        ...PUBLISHED_IDS.map((id) => `${SITE}/${id}/`),
        ...tags.map((tag) => `${SITE}/tags/${tag}/`)
    ]) {
        assert.ok(urls.includes(expected), `sitemap URL missing: ${expected}`);
    }
    for (const url of urls) assert.ok(await resolvesFrom(url, `${SITE}/`), `sitemap URL is broken: ${url}`);
});

test("speculative decoding figures reserve space and defer offscreen downloads", async () => {
    const html = await readFile(path.join(DIST, "spec-decode/index.html"), "utf8");
    const images = [...html.matchAll(/<img\b[^>]*class="media-figure-image"[^>]*>/g)].map((match) => match[0]);
    assert.equal(images.length, 7);
    for (const image of images) {
        assert.match(image, /loading="lazy"/);
        assert.match(image, /decoding="async"/);
        assert.ok(Number(attributeValues(image, "width")[0]) > 0);
        assert.ok(Number(attributeValues(image, "height")[0]) > 0);
    }
    const chart = images.find((image) => image.includes("performance-illusion-figure-1.png"));
    assert.equal(attributeValues(chart, "width")[0], "1344");
    assert.equal(attributeValues(chart, "height")[0], "1005");
    for (const font of ["source-serif-4-variable", "source-sans-3-variable"]) {
        const link = html.match(new RegExp(`<link\\b[^>]*href="/fonts/${font}\\.woff2"[^>]*>`))?.[0];
        assert.ok(link, `missing preload for ${font}`);
        assert.match(link, /rel="preload"/);
        assert.match(link, /as="font"/);
        assert.match(link, /crossorigin/);
    }
});

test("article reading tools preserve metadata, links, and relevant recommendations", async () => {
    const html = await readFile(path.join(DIST, "spec-decode/index.html"), "utf8");
    assert.doesNotMatch(html, /class="(?:post-author|figure-open|code-toolbar)"/);
    const mobileToc = html.match(/<nav class="toc-mobile"[\s\S]*?<\/nav>/)?.[0];
    assert.ok(mobileToc);
    assert.match(mobileToc, /<details><summary>\s*Contents/);
    assert.match(mobileToc, /class="toc-chevron"/);
    assert.match(mobileToc, /href="#starting-with-the-constraints"/);
    assert.match(html, /href="#starting-with-the-constraints"/);
    const primaryMeta = html.match(/<div class="post-meta-row">([\s\S]*?)<\/div>/)?.[1];
    assert.match(primaryMeta, /min read/);
    assert.doesNotMatch(primaryMeta, /Updated/);
    assert.match(html, /class="post-updated"/);
    const figureLink = html.match(/<a class="figure-full-size"[^>]*>/)?.[0];
    assert.equal(attributeValues(figureLink, "href")[0], "/blog/spec-decode/surprisal.svg");
    assert.equal(attributeValues(figureLink, "target")[0], "_blank");

    // The GPU post shares all three tags with layout algebra; the newer high-dims post shares only ML.
    const gpu = await readFile(path.join(DIST, "nvfp4-blackwell-gemv/index.html"), "utf8");
    const recommendations = gpu.match(/<section class="read-next">([\s\S]*?)<\/section>/)?.[1];
    const links = attributeValues(recommendations, "href");
    assert.equal(links[0], "/layout-algebra/");
    assert.equal(links.length, 2);
    assert.equal(new Set(links).size, 2);
    assert.ok(!links.includes("/nvfp4-blackwell-gemv/"));
});

test("resume export is the only resume source in the site", async () => {
    const pdf = await readFile(path.join(DIST, "resume.pdf"));
    assert.equal(pdf.subarray(0, 5).toString(), "%PDF-");
    const siteFiles = await filesUnder(ROOT);
    const resumeSources = siteFiles.filter(
        (file) => !file.includes(`${path.sep}node_modules${path.sep}`) && file.endsWith(".typ")
    );
    assert.deepEqual(resumeSources, []);
});
