import { site } from '../data/site';

export const locales = ['en', 'ja'] as const;
export type Locale = (typeof locales)[number];

interface UiStrings {
  description: string;
  keywords: string;
  navigation: Record<'home' | 'demo' | 'manifesto' | 'technote' | 'docs', string>;
  language: string;
  menu: string;
  quickStart: string;
  listenDemo: string;
  toc: string;
  backToContents: string;
  provenance: string;
  mathRegion: string;
  tableRegion: string;
  skip: string;
  screenshotAlt: string;
  edit: string;
  sourceBefore: string;
  sourceAfter: string;
}

export const ui: Record<Locale, UiStrings> = {
  en: {
    description: site.tagline,
    keywords: 'generative music instrument, generative music, algorithmic composition, psychoacoustics, consonance, emergent harmony, music cognition, artificial life, autonomous agents, open source, direct cognitive coupling, rust',
    navigation: { home: 'Home', demo: 'Demo', manifesto: 'Manifesto', technote: 'Technote', docs: 'Docs' },
    language: '日本語', menu: 'Menu', quickStart: 'Quick Start →', listenDemo: 'Listen in Browser →', toc: 'Table of Contents',
    backToContents: 'Back to contents', provenance: 'Provenance and page details',
    mathRegion: 'Scrollable equation', tableRegion: 'Scrollable table', skip: 'Skip to main content',
    screenshotAlt: 'Conchordal interface during a performance: level meters and waveform, a harmony circle, the modeled listener\'s auditory salience, meter circle, beat grid and tempo traces, the Habitat panel showing Voices and Flora as points on the consonance field across a frequency axis, and subjective intensity, roughness and harmonicity plots.',
    edit: 'Edit this page', sourceBefore: 'Source code available on ', sourceAfter: '.',
  },
  ja: {
    description: '直接認知結合による生成音楽システム',
    keywords: '生成音楽, 生成音楽楽器, アルゴリズム作曲, 心理音響, 協和, 創発する調和, 音楽認知, 人工生命, 自律エージェント, オープンソース, 直接認知結合, Rust',
    navigation: { home: 'Home', demo: 'Demo', manifesto: 'Manifesto', technote: 'Technote', docs: 'Docs' },
    language: 'EN', menu: 'Menu', quickStart: 'クイックスタート →', listenDemo: 'ブラウザで聴く →', toc: '目次',
    backToContents: '目次に戻る', provenance: '出典・ページ情報',
    mathRegion: '横スクロールできる数式', tableRegion: '横スクロールできる表', skip: '本文へ移動',
    screenshotAlt: 'Conchordalの演奏中の画面。レベルメーターと波形、和声の円表示、聴き手モデルの聴覚的顕著性、拍節の円表示・拍の格子・テンポの推移、周波数軸上の協和の場にVoiceとFloraを点で示すHabitatパネル、主観的な強さ・粗さ・調波性のグラフを表示している。',
    edit: 'このページを編集', sourceBefore: 'ソースコードは ', sourceAfter: ' で公開されています。',
  },
};
