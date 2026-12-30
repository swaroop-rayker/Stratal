// SCR-11 Inspect: header-only model inspection (REG-1.9, REG-1.10; SCR-08templates_v1 frames E & E2).
import { useState } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router";

import { useInspectModel } from "../../api/inspect";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes, count } from "../../lib/format";
import { useCrumbs } from "../../shell/hooks";
import { TemplateDiagramView, TemplateListView } from "../build/TemplateDiagramView";

function formatVal(v: unknown): string {
  if (typeof v === "string") return v;
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return JSON.stringify(v);
}

export function InspectScreen({ kind }: { kind: "pretrained" | "file" | "huggingface" }) {
  const navigate = useNavigate();
  const params = useParams();
  const [searchParams] = useSearchParams();
  const rawId = kind === "pretrained" ? (params.name ?? "") : (params["*"] ?? "");
  const revision = kind === "huggingface" ? searchParams.get("revision") : null;
  const [component, setComponent] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [diagramView, setDiagramView] = useState<"canvas" | "list">("canvas");

  const query = useInspectModel(kind, rawId, component, revision);
  const rep = query.data;

  useCrumbs([
    { label: "Models", to: "/models" },
    {
      label:
        kind === "pretrained"
          ? "Downloaded"
          : kind === "huggingface"
            ? "Hugging Face (remote)"
            : "Inspect folder",
      to: "/models",
    },
    { label: rep?.display_name ?? rawId },
    { label: "Inspect" },
  ]);

  function openInBuilder() {
    if (!rep?.builder_template) return;
    void navigate(
      `/models/build?mode=templates&template=${encodeURIComponent(rep.builder_template.template_id)}`,
      { state: { inspectConfig: rep.builder_template.params, inspectSource: rep.display_name } },
    );
  }

  function copyJson() {
    if (!rep) return;
    void navigator.clipboard.writeText(JSON.stringify(rep, null, 2));
    setCopied(true);
    setTimeout(() => { setCopied(false); }, 1500);
  }

  if (query.isError) {
    return (
      <div className="scr09">
        <ErrorState
          error={query.error}
          title="Model could not be inspected"
          onRetry={() => void query.refetch()}
        />
      </div>
    );
  }

  if (query.isLoading || !rep) {
    return (
      <div className="scr09">
        <Skeleton width={460} height={32} />
        <Skeleton width={920} height={420} />
      </div>
    );
  }

  const weightComps = rep.components.filter((c) => c.has_weights);

  return (
    <div className="scr09">
      <div className="phead">
        <h1>
          {rep.display_name} ({rep.format})
        </h1>
        {kind === "huggingface" ? <Badge tone="info">Remote · inspect only</Badge> : null}
        <span className="sub">
          {kind === "huggingface"
            ? `Read from remote Hugging Face headers via HTTP Range only: ${bytes(rep.header_bytes_read)} (${count(rep.header_bytes_read)} bytes) — 0 weight bytes downloaded out of ${bytes(rep.disk_bytes)} (REG-1.9, REG-1.11).`
            : `Read from headers and metadata only: ${count(rep.header_bytes_read)} bytes. No weights were loaded (REG-1.9).`}
        </span>
      </div>

      {weightComps.length > 1 ? (
        <div className="tabs" role="tablist" aria-label="Model components">
          {weightComps.map((c) => (
            <button
              key={c.name}
              type="button"
              role="tab"
              className="tab"
              aria-selected={(rep.active_component ?? weightComps[0]?.name) === c.name}
              onClick={() => { setComponent(c.name); }}
            >
              {c.name}
              <span className="count">{c.class_name}</span>
            </button>
          ))}
        </div>
      ) : null}

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "minmax(340px, 470px) 1fr",
          gap: "var(--sp-4)",
          alignItems: "start",
        }}
      >
        <div className="cards">
          <section className="card">
            <header>
              <h2>Files and metadata</h2>
              <Badge>REG-1.9</Badge>
            </header>
            <div className="b">
              <div className="kv2">
                {typeof rep.metadata.repo_id === "string" ? (
                  <>
                    <span>Repository</span>
                    <span>{rep.metadata.repo_id}</span>
                  </>
                ) : null}
                {typeof rep.metadata.revision === "string" ? (
                  <>
                    <span>Revision</span>
                    <span className="mono">{rep.metadata.revision}</span>
                  </>
                ) : null}
                {typeof rep.metadata.licence === "string" ? (
                  <>
                    <span>Licence</span>
                    <span>{rep.metadata.licence}</span>
                  </>
                ) : null}
                {typeof rep.metadata.pipeline_class === "string" ? (
                  <>
                    <span>Pipeline</span>
                    <span className="mono">{rep.metadata.pipeline_class}</span>
                  </>
                ) : null}
                <span>{kind === "huggingface" ? "Remote repo size" : "On disk"}</span>
                <span>
                  {bytes(rep.disk_bytes)} · {count(rep.file_count)}{" "}
                  {rep.file_count === 1 ? "file" : "files"}
                </span>
                <span>Weights</span>
                <span>
                  {count(rep.shard_count)} {rep.format}{" "}
                  {rep.shard_count === 1 ? "file" : "shards"}
                </span>
                <span>Tensors</span>
                <span>
                  {count(rep.tensor_count)} · {rep.dtypes.join(", ")}
                </span>
                {rep.architecture ? (
                  <>
                    <span>Architecture</span>
                    <span className="mono">{rep.architecture}</span>
                  </>
                ) : null}
              </div>
            </div>
          </section>

          {rep.config_mapping.length > 0 ? (
            <section className="card">
              <header>
                <h2>Config, mapped to the template</h2>
                <Badge>BUILD-2.1</Badge>
              </header>
              <div className="b">
                <div className="table-wrap">
                  <table className="t dense">
                    <thead>
                      <tr>
                        <th>config</th>
                        <th>value</th>
                        <th>template field</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rep.config_mapping.map((row) => (
                        <tr key={row.key}>
                          <td className="mono">{row.key}</td>
                          <td className="mono">{formatVal(row.value)}</td>
                          <td className="mono" style={{ color: "var(--accent)" }}>
                            {row.template_field}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          ) : rep.metadata.raw_config &&
            typeof rep.metadata.raw_config === "object" &&
            !Array.isArray(rep.metadata.raw_config) &&
            Object.keys(rep.metadata.raw_config).length > 0 ? (
            <section className="card">
              <header>
                <h2>Model config (config.json)</h2>
                <Badge>REG-1.9</Badge>
              </header>
              <div className="b">
                <div className="table-wrap" style={{ maxHeight: 320 }}>
                  <table className="t dense">
                    <thead>
                      <tr>
                        <th>key</th>
                        <th>value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(rep.metadata.raw_config).map(([k, v]) => (
                          <tr key={k}>
                            <td className="mono">{k}</td>
                            <td className="mono">{formatVal(v)}</td>
                          </tr>
                        ),
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          ) : null}

          <section className="card">
            <header>
              <h2>Parameter check</h2>
            </header>
            <div className="b">
              <div className="kv2">
                {rep.template_parameters !== null ? (
                  <>
                    <span>Template, from the config</span>
                    <span>{count(rep.template_parameters)}</span>
                  </>
                ) : null}
                <span>Headers, every tensor</span>
                <span>{count(rep.headers_total)}</span>
                {rep.adjustments.map((adj) => (
                  <div key={adj.name} style={{ display: "contents" }}>
                    <span>
                      <span className="mono">{adj.name}</span> ({adj.reason})
                    </span>
                    <span>− {count(Math.abs(adj.delta))}</span>
                  </div>
                ))}
                <span className="tot">Unique parameters</span>
                <span className="tot">{count(rep.unique_parameters)}</span>
              </div>

              {rep.template_match === true ? (
                <div className="callout ok" role="status">
                  <Icon name="check" />
                  <span>
                    <b>The template and the files agree.</b> Tied weights are counted once.
                  </span>
                </div>
              ) : rep.template_match === false && rep.template_delta !== null ? (
                <div className="callout info" role="status">
                  <Icon name="info" />
                  <span>
                    Template differs from headers by {count(Math.abs(rep.template_delta))}{" "}
                    parameters.
                  </span>
                </div>
              ) : (
                <div className="callout info" role="status">
                  <Icon name="info" />
                  <span>
                    <b>Diagram generated from tensor headers and shapes.</b> Parameter counts are
                    exact (REG-1.11).
                  </span>
                </div>
              )}

              <div style={{ display: "flex", gap: "var(--sp-2)", flexWrap: "wrap" }}>
                <Button
                  variant="primary"
                  disabled={!rep.builder_template}
                  onClick={openInBuilder}
                >
                  Open in the builder…
                </Button>
                <Button size="sm" onClick={copyJson}>
                  {copied ? "Copied" : "Copy as JSON"}
                </Button>
              </div>
              <span className="note">
                {rep.builder_template
                  ? "Opens the shape with random weights as a from-scratch design (REG-1.10). Designs over 100 M parameters can be studied and scaled down, not trained as-is."
                  : "Without a matching template there are no fields to change, so it cannot be opened in the builder."}
              </span>
            </div>
          </section>
        </div>

        <div className="cards">
          <section className="card">
            <header>
              <h2>Tensors, grouped by repeated name</h2>
              <Badge>
                {count(rep.tensor_groups.length)} patterns · {count(rep.tensor_count)} tensors
              </Badge>
            </header>
            <div className="b">
              <div className="table-wrap" style={{ maxHeight: 380 }}>
                <table className="t dense">
                  <thead>
                    <tr>
                      <th>name</th>
                      <th className="r">count</th>
                      <th className="r">shape</th>
                      <th className="r">parameters</th>
                      <th>dtype</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rep.tensor_groups.map((g, i) => (
                      <tr key={`${g.pattern}-${String(i)}`} style={g.tied ? { opacity: 0.6 } : undefined}>
                        <td className="mono">
                          {g.pattern}
                          {g.index_range ? (
                            <span className="note"> ({g.index_range})</span>
                          ) : null}
                        </td>
                        <td className="r">× {g.count}</td>
                        <td className="r">{g.shape.join(" × ")}</td>
                        <td className="r">{count(g.parameters)}</td>
                        <td className="mono">{g.note || g.dtype}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {rep.diagram && rep.diagram.cols.length > 0 ? (
            <section className="card">
              <header>
                <h2>Architecture diagram</h2>
                <Badge>REG-1.11</Badge>
                <span className="spacer" />
                <span className="sub">generated from tensors · exact counts</span>
                <span className="group-btns" role="group" aria-label="Diagram view">
                  <Button
                    size="sm"
                    aria-pressed={diagramView === "canvas"}
                    onClick={() => { setDiagramView("canvas"); }}
                  >
                    Canvas
                  </Button>
                  <Button
                    size="sm"
                    aria-pressed={diagramView === "list"}
                    onClick={() => { setDiagramView("list"); }}
                  >
                    List
                  </Button>
                </span>
              </header>
              <div className="b scr08" style={{ maxHeight: 540 }}>
                {diagramView === "canvas" ? (
                  <TemplateDiagramView
                    diagram={rep.diagram}
                    selectedSection={null}
                    badSections={new Set()}
                  />
                ) : (
                  <TemplateListView diagram={rep.diagram} />
                )}
              </div>
            </section>
          ) : null}

          {rep.module_tree.length > 0 ? (
            <section className="card">
              <header>
                <h2>Module tree</h2>
                <span className="spacer" />
                <span className="sub">from tensor names · exact counts</span>
              </header>
              <div className="b">
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  {rep.module_tree.map((node) => (
                    <div
                      key={node.path}
                      style={{
                        display: "grid",
                        gridTemplateColumns: "260px 1fr 110px",
                        gap: "var(--sp-3)",
                        alignItems: "center",
                        fontFamily: "var(--font-mono)",
                        fontSize: "var(--fs-12)",
                      }}
                    >
                      <span style={{ paddingLeft: node.depth * 18 }}>
                        <b>{node.label}</b>
                      </span>
                      <span
                        style={{
                          height: 8,
                          background: "var(--surface-sunken)",
                          borderRadius: "var(--r-pill)",
                          overflow: "hidden",
                        }}
                      >
                        <i
                          style={{
                            display: "block",
                            height: "100%",
                            width: `${String(Math.min(100, node.share))}%`,
                            background: "var(--accent)",
                          }}
                        />
                      </span>
                      <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
                        {count(node.parameters)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </section>
          ) : null}
        </div>
      </div>
    </div>
  );
}
