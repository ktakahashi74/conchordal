# エディタ設定（LSP）

Conchordal には、名前付きで呼び出せる全 API とホバー説明を収めた Rhai LSP 定義ファイルが付属している。対応エディタと接続すれば、`place`、`harmonic`、`.sustain()`、`.send(habitat_bus)` などの補完、ホバー表示、定義ジャンプ、診断を利用できる。なお、バスを結合する `|` は演算子であり名前付き関数ではないため、定義ファイルには含まれない。

設定の核になるファイルはリポジトリ最上位の二つである。

- `Rhai.toml` — `rhai-lsp` が読み込むワークスペース設定
- `rhai-defs/conchordal.d.rhai` — 説明コメント付きの自動生成型・関数定義

開発元の [rhai-lsp](https://github.com/rhaiscript/lsp) は自らを実験的かつ未完成と位置づけており、一般用途での安定動作は保証していない。補助ツールとして割り切ったうえで利用する場合、crates.io には公開されていないため Git リポジトリから直接インストールする。

```bash
cargo install --git https://github.com/rhaiscript/lsp rhai-cli
```

これにより、`lsp` サブコマンドを持つ `rhai` 実行ファイルが入る。

## VS Code

公式の [Rhai](https://marketplace.visualstudio.com/items?itemName=rhaiscript.vscode-rhai) 拡張機能は現在構文強調のみを提供しており、`rhai-lsp` を起動しない。LSP 機能を使うには、Conchordal のワークスペース直下から次のコマンドを起動できる LSP クライアント拡張機能を使う。

```bash
rhai lsp stdio --config Rhai.toml
```

## Neovim 0.11以降

```lua
vim.lsp.config("rhai", {
  cmd = { "rhai", "lsp", "stdio", "--config", "Rhai.toml" },
  filetypes = { "rhai" },
  root_markers = { "Rhai.toml", ".git" },
})
vim.lsp.enable("rhai")
```

## Helix

`~/.config/helix/languages.toml` に次を追記する。

```toml
[[language]]
name = "rhai"
scope = "source.rhai"
file-types = ["rhai"]
language-servers = ["rhai-lsp"]

[language-server.rhai-lsp]
command = "rhai"
args = ["lsp", "stdio", "--config", "Rhai.toml"]
```

## Emacs（eglot）

```elisp
(add-to-list 'eglot-server-programs
             '(rhai-mode . ("rhai" "lsp" "stdio" "--config" "Rhai.toml")))
(add-hook 'rhai-mode-hook #'eglot-ensure)
```

## 定義ファイルを再生成する

定義ファイルと日英の [APIリファレンス](../reference/api.md) は、スクリプトエンジンへの登録面と `src/scripting/docs.rs` を結合して自動生成される。新しい版を取り込んだ際に補完や診断が噛み合わない場合は、次を実行して三ファイルを同期させる。

```bash
cargo run --bin gen_rhai_defs
```

生成物がエンジンと食い違うと自動テストが失敗する仕組みになっている。ただしエディタ上の実際の挙動は、実験的な言語サーバー本体とクライアント側の設定にも依存する。
