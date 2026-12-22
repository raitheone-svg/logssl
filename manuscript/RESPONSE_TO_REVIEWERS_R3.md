# Response to Reviewers — Round 3 (Camera-Ready Polish)

We thank the reviewer for the acceptance recommendation. The remaining camera-ready
items are resolved in the attached `manuscript.pdf`/`.tex`.

**1. Residual math/markup & spacing.** Removed the tight `\!` spacing in inline math
(now `d=128`, `w=0.1`, `g=8`, `w*=0.1`, etc.), rewrote the template-id sentence to
drop the trailing-semicolon-in-math artifact (`$e_{i,1},\ldots,e_{i,m}$, and for
each position...`), replaced "the ≈11-point gap" with "the roughly 11-point gap",
and changed "bucketised" to "binned" (which also avoids the line-break
hyphenation). We verified with `pdftotext` that the compiled PDF's text layer is now
free of literal `$`, "bucket ised", and the URL space.

**2. Table 3 header.** Rebuilt as a strict three-column table (`lcc`) with no spanning
rows; the two blocks are separated by a rule and each row is prefixed "Component:"
or "Objective:". There is no empty/fourth column.

**3. Metadata & URL spacing.** The repository URL is now typeset with `\nolinkurl`
on its own line, so it neither overflows the margin nor shows a break-space
(`https://anonymous.4open.science/r/logste-bgl`). Author names, affiliations and
e-mails remain placeholders for the authors to fill at camera-ready — this is the
only item that cannot be completed on our side.

All tables fit the text block (no overfull boxes), equations are numbered (1)–(2),
and all reported numbers are unchanged and measured.
