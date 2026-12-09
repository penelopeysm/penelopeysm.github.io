---
title: "Why write software?, or, a sort of contributing philosophy for Wren"
publishDate: "2026-12-09"
tags: ["programming"]
---

## Introduction

Outside of my work I still work on a lot of open-source software
The past month(ish) has been a real whirlwind in trying to get our 'new' probabilistic programming library, [Wren.jl](https://github.com/JuliaBayes/Wren.jl), ready for 'public release'.
(The interested reader can find more about this in [the introductory blog post](https://juliabayes.org/news/posts/2026-12-01-announcing-wren/).)

One of the things I'm most proud about is the fact that all of the documentation there was handwritten.
(The blog post above is as well.)
This took a _lot_ of time, not least because I'm a pretty critical editor of my own writing (and others' writing, too...).
Plenty of the code is also human-written, and anything that wasn't was human-designed or reviewed.
(In fact, the biggest contribution that an LLM made was a mechanical port of code from the now-defunct [ProbabilityMeasures](https://github.com/JuliaBayes/ProbabilityMeasures.jl) package to the [WrenDists](https://github.com/JuliaBayes/Wren.jl/tree/main/WrenDists) subpackage.)

One may very well ask why I did that.[^1]
In a world where 'vibe coding' is on the rise, seemingly capable of producing good results, and increasingly feted by the powers that be—especially in Julia—it has not escaped me that I am taking the road less travelled by.

Separately, I did claim last month that [I wanted to take a step back](2026-10-17-julia) from Julia and Bayesian software in particular.
Truthfully, I do still feel uncertain about what things I want to pursue in the future.
(And at the very least, I think I do deserve to get some proper sleep on weekdays!)
However, from my commit activity it must appear to the observer that I have no intention of actually changing my working patterns, despite threatening to do so; some confusion is therefore very justifiable.

I think that these two questions—one of why I developed Wren the way I did, one of what I intend to do in the future—are actually linked.
In short, I think limiting the amount of (note: not _eliminating_) LLM usage makes software more enjoyable, more aligned with my own principles, and therefore motivates me to keep working on it.

I make three propositions, each of which will be elaborated below:

1. Having a human in the loop creates code of higher quality.

2. Having a human in the loop creates a more positive social environment.

3. Wren is in a unique position where it can avoid success at all costs, and should do so. (Yes—that slogan is stolen from Haskell!)

Before we go on, I note that—given that I also happen to be the primary maintainer of Wren—this stance may also form the foundation of a policy on contribution and AI usage (which currently does not exist).
Whilst I am not naturally inclined towards laying down decrees, I do recognise that I have a significant level of influence on the direction of the project.
So, this post is also partly written with the aim of starting to tease out some axioms upon which we can build.

(To be continued...)

## Better code

## Better environment

## Avoid success at all costs

## Footnotes

[^1]: I use the singular pronoun 'I' not to imply that all the work was done by me; [many valuable contributions were made by others](https://github.com/JuliaBayes/Wren.jl/graphs/contributors), but the primary maintainer _is_ me, so a majority of the code went through me at some point.
