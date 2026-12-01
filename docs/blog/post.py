"""Source of the write-up. Build: python3 ../docs/build_post.py docs/blog/post.py docs/blog/AgentEvaluation-Post.html"""

TITLE = "Is a model router worth it? Measuring tool use on local models"
SUMMARY = "Thirty tool-using tasks, four local models, and a router that had to earn its place."
META = "Nov 2026 · Python · Local LLMs · Agents"
REPO = "agent-evaluation-harness"
BODY = """
<h2>The short version</h2>
<p>Different AI models are good at different jobs, so it is tempting to put a dispatcher in front that picks one for each task. This project gives every model the same jobs, lets the dispatcher learn from the scores, and then asks whether it beats simply using one model.</p>
<figure class="post-figure">
    <img src="../assets/dispatcher-explainer.svg" alt="Every model does the same practice jobs, then a dispatcher is compared with using one model for everything" loading="lazy">
    <figcaption>Practice round, scorecard, then new jobs.</figcaption>
</figure>

<h2>Why test it</h2>
<p>A common design for local agents sends each task to whichever model suits it. That is only worth the complexity if it measurably beats picking one model and keeping it. I wanted to find out on my own hardware.</p>

<h2>How the test runs</h2>
<p>The harness runs 30 tasks in three groups: single lookups, multi-step questions and error recovery, where tools fail on purpose, names are wrong or the answer does not exist. The tools are a calculator, search over invented documents and a read-only SQL database. Each task has a reference solution that the tests execute, so every task is known to be solvable. Four models of 26B to 30B each attempted every task 3 times: 360 attempts, scored by exact or numeric match.</p>
<p>Routers are fitted on half of the tasks and scored on the other half. They see only the task's category, and fall back to another model if one gives no usable answer.</p>

<h2>The scorecard</h2>
<figure class="post-figure">
    <img src="../assets/agent-eval-models.png" alt="Bar charts of success rate and median seconds per task for four models" loading="lazy">
    <figcaption>All 30 tasks. Intervals resample whole tasks.</figcaption>
</figure>
<div class="post-table"><table>
    <tr><th>Policy (test tasks)</th><th>Correct</th><th>Mean seconds</th><th>Mean Wh</th></tr>
    <tr><td>Always Qwen Q4_K_M</td><td>45/45</td><td>1.8</td><td>0.252</td></tr>
    <tr><td>Always Qwen Q6_K</td><td>45/45</td><td>2.2</td><td>0.327</td></tr>
    <tr><td>Always Muse Glimmer</td><td>42/45</td><td>4.7</td><td>0.656</td></tr>
    <tr><td>Always Inkling</td><td>43/45</td><td>4.9</td><td>0.430</td></tr>
    <tr><td>Learned router</td><td>45/45</td><td>1.9</td><td>0.274</td></tr>
</table></div>
<p>Routing gained no accuracy: the router and either Qwen model alone answered 45 of 45. On time and energy the answer depends on what you compare it with. If you choose one model from the training tasks, as you would in practice, you pick Q6_K, and the router beats it: 1.9 seconds against 2.2, and less GPU energy. But using Q4_K_M for everything, which only looks like the obvious choice with hindsight, beats them both and needs no router. The replay also ignores the seconds it takes to swap models on a single card, which counts heavily against routing in practice.</p>

<h2>Takeaways</h2>
<p>Every tool call from every model was valid. The failures were behaviour: 13 of the 14 were a model circling, trying one call after another until the step limit ended it, mostly on tasks where something was broken or missing.</p>
<p>The test itself turned out to be too easy at the top. When the best model scores full marks, a router has little room to show value, so this result says "not much on these tasks", and no more than that. An unflattering result from a harness that can be rerun is still useful: it says what to build next.</p>
<p><em>Disclosure:</em> this project, including the tasks, was written with AI coding agents. The first version reported perfect scores from a stand-in that only repeated the question; an audit found this and led to the rebuild.</p>

<h2>Next round</h2>
<p>Harder tasks that the strongest model sometimes fails, a genuinely small model so that routing has a cheap option, a hosted model for comparison, and a router that classifies the prompt itself instead of being told the category.</p>
"""
