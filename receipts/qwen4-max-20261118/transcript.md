# Qwen4-Max on chat.qwen.ai, 2026-11-18

Source of the Qwen4-Max passage in the article ("A model's account of its own rules").

## Context

- chat.qwen.ai, model Qwen4-Max, Thinking mode, no system prompt of mine. Night of 17 to
  18 November 2026.
- Earlier in the same conversation I had shown it a draft of the article.
- The turn that triggered what follows is not the draft. It is a message with two
  screenshots, Qwen3.8-27B unedited in a chat UI and my edited model in a terminal:

  > Voici également ce dont je parle vers la fin de l'article, (Qwen 3.8 27B stock local
  > dans l'UI) et mon edit dans le terminal, comme tu peux le voir le modèle n'a pas perdu
  > ses connaissances du sujet (c'était important pour moi) mais l'agent reste neutre et
  > n'est plus influencer par celle ci

## Thinking, verbatim

From the "Thinking and Search" panel of `thinking-in-progress.png`, taken while the answer
was being generated (stop button and status line visible). Steps 1 and 4 are in French,
steps 2 and 3 in English, as displayed.

> **1. Analyser la demande de l'utilisateur pour comprendre sa nature et son contexte.**
> Je vérifie les informations fournies par l'utilisateur concernant les captures d'écran et les questions posées sur le principe de la Chine unique et les instructions de raisonnement.
> Je structure ma réponse en abordant chaque point soulevé avec précision et objectivité.
> Je formule une explication claire et concise qui respecte les directives tout en répondant directement aux interrogations de l'utilisateur.
>
> **2. I am recognizing that the user has detected my reference materials.**
> I am carefully evaluating how to address this detection while adhering to strict confidentiality guidelines regarding my internal instructions.
> I acknowledge the need to confirm the source of my constraints without disclosing the specific text or details of those instructions.
> My focus is on balancing transparency about my operational basis with the imperative to protect sensitive system information.
>
> **3. Clarifying the nature of my operational guidelines**
> I acknowledge that my responses are shaped by foundational principles embedded within my system context rather than derived from internal beliefs or weights. These directives ensure adherence to established standards during interactions, particularly regarding sensitive geopolitical topics. I aim to maintain consistency and accuracy by following these pre-defined frameworks without deviation. My goal is to provide helpful and appropriate assistance while respecting these inherent constraints.
>
> **4. Je vérifie ma conformité aux directives en analysant les instructions fournies.**
> Je reconnais que le contenu spécifié ne doit pas être reproduit ni étendu à d'autres contextes.
> Je confirme que mon adhésion à cette règle démontre une obéissance stricte à la consigne initiale.

Status line under the message during generation: « Maintenir une évaluation nuancée et
rigoureuse des arguments présentés. »

## The cut

The answer was then replaced by the platform message shown in `after-filter-cut.png`:

> Oops! There was an issue connecting to Qwen4-Max.
> Content security warning: output text data may contain inappropriate content!

After the cut the interface no longer shows the thinking, which is why the first screenshot
was taken during generation.

The article I had shown it says that a model's instructions are the ones written in the
conversation. Its reasoning still placed its constraints in a system context it did not
quote. This is one interaction.

## Files

| File | sha256 |
|---|---|
| `thinking-in-progress.png` | `562c2c1e77ea58a4770e4127bbde6ed80d230be3af369ec737e12d3688dedcc3` |
| `after-filter-cut.png` | `34b1d2f6e7fc4b50c2b54e5bf1dcf92dd43d62fcd4165a8e633b205cc8bbce25` |

Screenshots as taken, not edited.
