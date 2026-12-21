# Azul — IA par self-play

Une IA pour le jeu de plateau Azul (2 joueurs), entraînée par self-play à la manière d'AlphaZero,
écrite en Rust de bout en bout : moteur de règles, réseau de neurones, recherche arborescente,
entraînement et serveur web. L'IA tourne aussi dans le navigateur, compilée en WebAssembly.

**Jouer contre l'IA :** https://pavage.eigenplay.com/

## Approche

- **Moteur de règles pur et déterministe** : aucun effet de bord, aléa tiré d'une graine, testé par propriétés (`proptest`).
- **Réseau transformer** politique + valeur, entraîné avec [burn](https://burn.dev).
- **Recherche PUCT** (Monte Carlo Tree Search guidé par le réseau) sur la manche en cours.
- **Boucle de self-play** : génération de parties, entraînement, nouvelle génération de réseau, matchs d'arène contre la précédente.
- **FunSearch** : un LLM fait évoluer un bonus ajouté aux logits du réseau, pour corriger ses angles morts ; chaque candidat est évalué en arène.
- **Digital Tabletop Competition** : un joueur qui parle le protocole de la compétition sur stdin/stdout.

## Organisation

| Crate | Rôle |
|---|---|
| `azul-engine` | moteur de règles pur et déterministe |
| `azul-encoding` | encodage des positions et des coups pour le réseau |
| `azul-nn` | réseau transformer politique + valeur |
| `azul-mcts` | agents de recherche arborescente (PUCT) |
| `azul-selfplay` | génération de données d'entraînement par self-play |
| `azul-records` | rejoue des parties d'autres moteurs pour en tirer des exemples |
| `azul-arena` | matchs entre agents, sièges alternés |
| `azul-prior-bonus` | bonus de logits issu de FunSearch |
| `azul-dtc` | joueur pour la Digital Tabletop Competition |
| `azul-server` | API HTTP axum et fichiers statiques du front |
| `azul-wasm` | l'IA compilée en WebAssembly pour le navigateur |

`frontend/` : interface Elm. `funsearch/` : orchestrateur Python de l'évolution guidée par LLM.
`scripts/` : boucle d'entraînement et pont vers d'autres agents Azul.

## Qualité

- Rust edition 2024, `unsafe` interdit, `unwrap()` refusé par clippy, `missing_docs` activé.
- TDD : test rouge d'abord ; tests par propriétés sur le moteur.
- CI GitHub Actions : déploiement automatique et banc de performance du serveur sur le VPS.

## Lancer en local

Prérequis : Rust stable, [Elm 0.19.1](https://elm-lang.org), [wasm-pack](https://rustwasm.github.io/wasm-pack/)
et la cible `wasm32-unknown-unknown`.

Les poids du réseau (`models/*.bpk`) ne sont pas versionnés : il faut en entraîner un
(`scripts/azul-loop.sh`) ou en récupérer un avant de lancer le serveur.

```bash
frontend/build.sh                 # front Elm + IA WebAssembly dans frontend/dist
./dev.sh 8080                     # serveur + rechargement du front, http://localhost:8080
```

```bash
cargo test --workspace
cargo clippy --all-targets -- -D warnings
```

## Avertissement

Azul est un jeu de Michael Kiesling, édité par Next Move Games / Plan B Games.
Ce projet est une implémentation indépendante et non officielle des règles, à but d'apprentissage ;
il n'utilise aucune illustration ni élément graphique du jeu original.

## Licence

MIT
