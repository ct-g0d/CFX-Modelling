import os

files = [
  "content/00-orientation.js",
  "content/00b-primer.js",
  "content/01-language-models.js",
  "content/02-tokenization.js",
  "content/03-attention.js",
  "content/04-transformer.js",
  "content/05-pretraining.js",
  "content/06-parallelism.js",
  "content/07-finetuning.js",
  "content/08-inference.js",
  "content/09-evaluation.js",
  "content/10-compute.js",
  "content/11-data-engineering.js",
  "content/12-moe.js",
  "content/13-long-context.js",
  "content/14-compression.js",
  "content/15-inference-serving.js",
  "content/16-distillation.js",
  "content/17-reasoning.js",
  "content/18-rag.js",
  "content/19-agents.js",
  "content/20-safety.js",
  "content/21-architectures.js",
  "content/22-consciousness.js",
  "content/90-appendix-a-glossary.js",
  "content/91-appendix-b-exam.js",
  "content/92-appendix-c-cheatsheet.js",
]

out = ["/* COURSE BUNDLE: Auto-generated all-in-one ultra-fast bundle */\n"]
for f in files:
    with open(f, 'r', encoding='utf-8') as fp:
        c = fp.read()
    out.append(f"/* --- {f} --- */\n" + c + "\n")

bundle_text = "".join(out)
os.makedirs('assets', exist_ok=True)
with open('assets/course-bundle.js', 'w', encoding='utf-8') as fp:
    fp.write(bundle_text)

print(f"Bundled {len(files)} files into assets/course-bundle.js ({len(bundle_text)/1024:.1f} KB)")

# Bundle English translations (content-en/*.js -> assets/course-bundle-en.js)
en_out = ["/* COURSE BUNDLE (EN): Auto-generated English translation bundle */\n"]
en_count = 0
for f in files:
    en_path = f.replace("content/", "content-en/", 1)
    if os.path.exists(en_path):
        with open(en_path, 'r', encoding='utf-8') as fp:
            c = fp.read()
        en_out.append(f"/* --- {en_path} --- */\n" + c + "\n")
        en_count += 1

en_bundle_text = "".join(en_out)
with open('assets/course-bundle-en.js', 'w', encoding='utf-8') as fp:
    fp.write(en_bundle_text)

print(f"Bundled {en_count}/{len(files)} EN files into assets/course-bundle-en.js ({len(en_bundle_text)/1024:.1f} KB)")
