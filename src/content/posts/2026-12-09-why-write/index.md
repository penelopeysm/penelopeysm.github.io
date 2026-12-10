---
title: "Why write software?, or, a sort of contributing philosophy for Wren"
publishDate: "2026-12-09"
tags: ["programming"]
---

## Introduction

Outside of my work I still work on a lot of open-source software.
The past month(ish) has been a real whirlwind in trying to get our 'new' probabilistic programming library, [Wren.jl](https://github.com/JuliaBayes/Wren.jl), ready for 'public release'.
(The interested reader can find more about this in [the introductory blog post](https://juliabayes.org/news/posts/2026-12-01-announcing-wren/).)

One of the things I'm most proud of is the fact that all of the documentation there was handwritten.
(The blog post above is as well.)
This took a _lot_ of time, not least because I'm a pretty critical editor of my own writing (and others' writing, too...).
Plenty of the code is also human-written, and anything that wasn't was human-designed or reviewed.
(In fact, the biggest contribution that an LLM made was a mechanical port of code from the now-defunct [ProbabilityMeasures](https://github.com/JuliaBayes/ProbabilityMeasures.jl) package to the [WrenDists](https://github.com/JuliaBayes/Wren.jl/tree/main/WrenDists) subpackage.)

One may very well ask why I did that.[^singular]
In a world where 'vibe coding' is on the rise, seemingly capable of producing good results, and increasingly feted by the powers that be—especially in Julia—it has not escaped me that I am taking the road less travelled by.

Separately, I did claim last month that [I wanted to take a step back](2026-10-17-julia) from Julia and Bayesian software in particular.
Truthfully, I do still feel uncertain about what things I want to pursue in the future.
(And at the very least, I think I do deserve to get some proper sleep on weekdays!)
However, from my commit activity it must appear to the observer that I have no intention of actually changing my working patterns, despite threatening to do so; some confusion is therefore very justifiable.

These two questions—one of why I developed Wren the way I did, one of what I intend to do in the future—are actually pretty closely linked.
In short, I think limiting the amount of (note: not _eliminating_) LLM usage makes software more enjoyable, is more aligned with my own principles, and therefore motivates me to keep working on it.

I make three propositions, each of which will be elaborated below:

1. Having a human in the loop creates code of higher quality.

2. Having a human in the loop creates a more positive social environment.

3. Wren is in a unique position where it can avoid success at all costs, and should do so.

Before we go on, I note that—given that I also happen to be the primary maintainer of Wren—this stance may also form the foundation of a policy on contribution and AI usage (which currently does not exist).
Whilst I am not naturally inclined towards laying down decrees, I do recognise that I have a significant level of influence on the direction of the project.
So, this post is also partly written with the aim of starting to tease out some axioms upon which we can build.

## Better code

My first proposition is intentionally carefully worded: I assert that *having a human in the loop* creates code of higher quality.
That is to say, _a combined human plus LLM_ can do better code than just an LLM.

There are already plenty of tasks which an LLM can do way better or faster than a human.
For example, making minimal reproducible examples, mechanical refactorings, or finding edge cases, are all things which modern LLMs excel at.
Thus, I think it's futile and counterproductive to insist that _no_ LLM usage happen.
Indeed, there are also plenty of joyless tasks for which it can often be better to use an LLM in order to free up human time for the more interesting tasks.

However, there are also things which LLMs are not good at.[^selfbelief]
Chief among these are code design and architecture, the quality of prose (docs or comments), and tests.
I have complained a lot about LLM prose before, but (apart from the stilted writing style) my main gripe is that they hurl facts at the reader and expect the reader to put them together into a coherent story.
It often requires an unjust amount of cognitive overhead to unpick this and find the nuggets of meaning in LLM docs.
As for tests, LLMs often seem too inclined to chase code coverage and don't think about what a good test really is.
(I could write another full blog post on testing philosophy and [how Jane Street / OCaml has influenced me in this regard](https://blog.janestreet.com/the-joy-of-expect-tests/), but I'll spare the reader this for now.)

But the biggest flaw of 'vibe coding', in my opinion, is not even any of these individual flaws.
**It is the fact that handing power over to the LLM often suppresses the drive to actively think about how one might do something differently, or indeed how one might do something better!**
Apart from the most trivial features, it is rare in software for there to be an objectively best way to do something.
Every approach has some kind of tradeoff.
When I review a PR, for example, I *want* to see evidence that these alternatives were thought about.
(Pro tip if you're applying to Jane Street: your interviewers will want to see this too.)
Only by forcing ourselves to think about these questions, can we reach a principled, self-consistent, view of our own creation, where we justify the technical decisions we are making and thus have a basis on which to make future decisions.

To this end, I think that good code requires _a human in the loop_: somebody who makes decisions and can justify and take responsibility for them.
This is even if the implementation may have been done (perhaps even in large parts) with an LLM.
In fact, human-written code can almost always benefit from being reviewed by an LLM prior to actually opening a pull request, as this is an easy way to surface considerations that the original writer might not have thought of.

None of this is to exclude newer contributors who have not yet developed their own 'taste' in software.
However, if you find yourself in this category, your aim should really be to develop that taste, so that you can go on to do better things yourself.
Delegating decision-making to an LLM will prevent this from ever happening.
By all means, _use the LLM to help you learn_, and bounce ideas off it; but you shouldn't take the easy path of _not thinking about what you do_.

## Better environment

The technical aspects of LLM usage are one part of why I'm averse to them, but anyone who has done open-source in the age of AI will know that that is hardly the only part, and perhaps not even the main part.
I complained about LLM prose being difficult to parse above, but that alone cannot account for the visceral frustration that I feel whenever I read docs that are obviously slop.
(From various posts on Julia Discourse, it's clear that this topic also provokes similarly impassioned sentiments in other people.)

That emotional response can only be explained by the fact that slop docs break an unspoken social contract: **where two parties engage in some communication we each expect the other to engage in it as seriously as we are.**
For example, it's not fun having a conversation with somebody who's not listening.
Likewise, why should *I* spend my time parsing LLM docs, when *the other person* has clearly not spent the same effort in writing these docs down?

I believe a lot of Discourse discourse about AI focuses too much on so-called 'objective' problems with AI—for example the poor quality of prose, or the (very real) environmental and societal problems caused by AI—but shies away from attacking the real problem, which is that we don't like exchanges with asymmetrical effort levels.
It's very nice to think that we can 'logic' our way through all disagreements, but I don't think that this is one of them.

This problem is not new at all, in fact!
If you go back several years to the glory days of Stack Exchange (an old haunt of mine—I contributed a lot of Q&As there!), a number of sites had so-called bans on 'homework' questions.
These had rationales that were often very well-intended: for example, it was bad to spoonfeed a student an answer (which is very true).
However, the *de facto* reason for its existence was that nobody liked dealing with questions where the asker demanded an answer without putting in a corresponding amount of effort themselves, or genuinely engaging with the process.
Despite many attempts to move away from that definition, none of them succeeded, and looking back I think that's simply because few people wanted to give up the ability to get rid of one-sided questions.[^homework]

Unfortunately, on projects where development has now been mostly driven by bots, I think that we lose the ability to connect with the people we're actually working with, and to genuinely feel like we are working towards a shared goal.
This goes both ways (and I've indeed been on both sides of it): if [maintainers only respond with AI](https://github.com/sefffal/PairPlots.jl/issues/80) it can really feel like my work is not valued, and conversely [if contributors only respond with AI](https://github.com/TuringLang/Turing.jl/pull/2740) it feels rude and a massive waste of my time as I could probably prompt Claude or even handwrite the code faster.
This isn't the sort of experience I want people to have when working on Wren.[^oss]

I don't yet know the _exact_ boundaries that I would draw for a contributing / AI usage policy.
But I think that we cannot solely focus on the 'LLM code is low-quality' point, because LLM code _has_ improved at a frightening pace, and there may well come a day where it is very high-quality.
Yet, even in that universe, I would still not want to engage in a project where I don't feel respected.
And on my part, I can assure contributors that my own comments or review as a maintainer will always be human-generated versions of my own thoughts: these thoughts may certainly have been formed with the assistance of an LLM, but I will uphold my own side of this contract by engaging faithfully with the code.

## Avoid success at all costs

For those who aren't aware, 'avoid success at all costs' is an, or possibly _the_, unofficial slogan for [my favourite programming language, Haskell](https://www.haskell.org/).
It's meant to be at least slightly funny, in that it can be read in two ways.
The 'natural' reading is: `(avoid success) at all costs`—or in other words, force your software to fail.
The intended reading is really `avoid (success at all costs)`, i.e., you can succeed, but do not sacrifice everything in order to do so.[^haskell]

The success or failure of a given piece of software is often due to a number of reasons—some of which may be out of the control of, or run contrary to the intentions of, the creators and maintainers.
In the case of Wren, there may not be all that many _technical_ design decisions.
(Perhaps this may change over time, but I would say that from a technical point of view the library is still immature and open to being shaped by cogent arguments.)

However, if we take my previous two points as true, then `avoiding (success at all costs)` can be taken to mean: do not sacrifice code quality or the social experience of working on Wren, in order to make it more widely used or more featureful.

This is, in fact, a luxury that is afforded to Wren simply because it is the product of maintainers' free time.
If Wren was part of an academic research group—as is the case for a lot of scientific software—then there would certainly be pressures to drive it in certain directions for the purposes of publishing papers or grants.
Likewise, if it was part of my day job, I would certainly expect to be answerable to someone who needed to use the library, and ultimately to the company's profitability.
In such cases, there may indeed be compelling arguments for increased, and increasingly unsupervised, usage of LLMs.

For this reason, I do not begrudge anybody who finds themselves in this situation and has to do it.
Often, LLMs can churn out code that is 'good enough'; and if that's what's needed, then so be it.
However, as I argue above, we _can_ do better than 'good enough', and I would like to do better than 'good enough'.

Ironically, it's very possible that Wren's best chance at success is indeed to not compromise on my principles.
I [previously wrote some reflections on working on Turing.jl](2026-04-30-turing), and one of my regrets was not being able to cultivate more external contributions beyond that of the core developer team.
While we can certainly _try_ to do better on Wren (for example, by making the social environment for contributors more pleasant!), I am not labouring under any illusion that it will in practice be any better.
Fundamentally, the contributor base for the average Julia package is small.
It's therefore likely—although I would love to be proven wrong—that development on Wren will mostly be tied to how much time I spend on it, which in turn is determined by how fun I find it!

[^singular]: I use the singular pronoun 'I' not to imply that all the work was done by me; [many valuable contributions were made by others](https://github.com/JuliaBayes/Wren.jl/graphs/contributors), but the primary maintainer _is_ me, so a majority of the code went through me at some point.

[^selfbelief]: I do recognise that it takes some level of self-belief (or, perhaps, arrogance!) to make this claim. However, I think that it's not unfair for me to have such a professional opinion. I refer the doubters to my CV :).

[^homework]: You might ask why one might want to get rid of a policy forbidding one-sided questions. There were many, in my opinion, noble reasons. One was that it was often unjustly applied to questions that were deemed 'too basic' to spend time on. Another more fundamental one was that Stack Exchange was supposed to be more like Wikipedia, in that its aims were to curate a set of knowledge. The 'help others' aspect of it was really a side-benefit. Thus, you *should* have felt positive about contributing knowledge, regardless of how much 'effort' the counterparty brought to the table.

[^oss]: In fact, I have some kind of hope that Wren will _explicitly_ be a place that invites people, especially those from underrepresented groups (and in particular women), to learn to do open-source contributions. Part of my motivation for making Wren was to have a project of my own where I could do such 'side quests'. That's a story for another time, and I don't know if it will happen, but a project with heavy AI usage is bound to give exactly the opposite impression.

[^haskell]: Although, see also [Simon Peyton Jones's keynote talk at JuliaCon 2026](https://youtu.be/uHlT5sFejXM?t=1162) where he notes that a strategy of '(avoid success) at all costs' might have benefits too.
