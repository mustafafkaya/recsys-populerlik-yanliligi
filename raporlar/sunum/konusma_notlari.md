# Presentation: speaker notes

Slides: *Personalized Re-ranking to Mitigate Popularity Bias in Movie Recommendations* (12 slides, English).
The deck itself lives in Claude Slides; download it from there as PDF or PowerPoint.
Charts: `kod/adim6_slayt_grafikleri.py` -> `sonuclar/adim6/slayt/`. Demo screenshot: `demo/index.html`, user 2329, λ = 0.8, EN.

## 1. Personalized Re-ranking to Mitigate Popularity Bias in Movie Recommendations

Hello, I am Mustafa Kaya. My project is about popularity bias in movie recommendations. The main question is simple: can we show users more lesser-known movies without losing much accuracy? I will explain the problem, the method, the results for four research questions, and then show a short live demo. The coloured line at the top shows how ratings are shared in MovieLens: 20% go to the most popular movies, 60% to the middle group and 20% to the long tail.

## 2. A few movies get most of the attention

Ratings in MovieLens are very unequal. The 95 most popular movies, only 2.6 percent of the catalog, get 20 percent of all ratings. Almost 70 percent of the movies, the long tail, share another 20 percent. A model trained on this data learns this skew and usually makes it even stronger. This is called popularity bias. It is bad for three reasons: users see movies they already know, tail movies are never shown, and users with niche taste are served worst. In the rest of the talk, grey means head, blue means mid and pink means tail.

## 3. Four questions

I ask four questions. RQ1: how strong is the bias of the base model, BPR-MF, compared with what users really watched? RQ2: how much can a re-ranking method called calibrated popularity, CP, reduce this bias, and how much accuracy do we lose? RQ3 is my own extension: CP has one weight, lambda, for all users. Does it help to give each group or each user its own lambda? RQ4: the re-ranker can only choose from the candidates of the base model. Does the size of this candidate list limit the result?

## 4. MovieLens-1M, split by time

I use MovieLens-1M: about six thousand users, 3,700 movies and one million ratings. Every rating is treated as one interaction. The split is by time for every user: the oldest 72 percent is training, the next 8 percent is validation, and the newest 20 percent is the test. So we always predict the future, never the past. Popularity groups are computed only from training data. I measure accuracy with NDCG, recall and precision at 10, bias with the tail share and catalog coverage, and miscalibration with the Jensen-Shannon distance between the user’s history mix and the list mix.

## 5. Two stages: retrieve, then re-rank

The method has two stages. First, BPR-MF, a matrix factorization model trained with the RecBole library, gives a score to every movie the user has not seen. The top 100 movies become the candidates. Then CP, calibrated popularity from Abdollahpouri and colleagues, builds the final top-10 list one movie at a time. At each step it takes the movie with the best mix of two goals: a high model score, and a list whose head, mid and tail shares are close to the user’s own history. Lambda sets the balance. With lambda zero we get the original list; with lambda one only the mix counts. I choose lambda on validation data: the largest value that loses at most 5 percent NDCG.

## 6. BPR-MF over-recommends popular movies

RQ1: how strong is the bias? On the left, the top bar is the average user’s history: 27 percent head, 57 percent mid and 17 percent tail movies. The bar below is what BPR-MF recommends: 48 percent head and only 4 percent tail. So head movies get almost twice their share, and tail movies less than a quarter. On the right I split users into three groups by how much they explore. Every group is affected, but the high explorers lose the most in absolute terms: 29 percent of their history is tail, but they get under 10 percent. Low explorers get almost no tail movies at all. So the answer to RQ1: the bias is strong.

## 7. CP doubles the tail share at a small cost

RQ2: what does CP achieve? The chart shows every lambda from 0 to 1. Moving right means more tail movies; moving down means less accuracy. The curve is flat at first: we get many tail movies for little accuracy. The pink dot is lambda 0.8, chosen on validation data only. On the test data the tail share doubles, from 3.9 to 7.7 percent, miscalibration falls by 60 percent, and catalog coverage grows. NDCG drops 5.5 percent, but recall almost does not change, so most relevant movies stay in the list and only move down a little. The changes in NDCG, tail share and miscalibration are statistically significant. Even at lambda one we do not reach the users’ own 16.6 percent; I come back to this in RQ4.

## 8. One user, before and after re-ranking

Now the live demo. Open demo/index.html from the repository; it works without internet. If something goes wrong, this screenshot shows the same view. User 2329 likes old movies, and 34 percent of their history is tail movies. On the left is the BPR-MF list: no tail movies at all. On the right is the CP list at lambda 0.8. Two tail movies enter the list, shown in pink. One of them, On the Town, is a movie this user really watched later, in the test period. The lines show that most movies only move down one or two places. Across all users, CP changes only 1.2 of the 10 movies on average, so the lists stay familiar. In the live demo, move the lambda slider or press Play to show the list changing step by step.

## 9. Personalizing the weight did not help

RQ3 is my own extension, and the answer is negative. I tried three ways to give users different lambdas. First, one lambda per exploration group: it lands on the same curve as a single lambda, and random groups do about as well. Second, a lambda tuned for every user on validation data and pulled towards the common value: it is worse on average at every budget. Each user has only about 13 validation movies, which is too few to choose a personal lambda. Third, a lambda from a formula that gives a bigger lambda to users whose BPR-MF list is far from their history: no gain at the 5 percent budget; it helps only when we allow 1 or 2 percent accuracy loss, and even there it is significant in only 2 to 3 of 5 seeds. The chart shows these two per-user variants over five seeds; below zero would be better than a single lambda. Why does it fail? The correction costs almost the same accuracy in every group, so there is no group where it is cheaper. And CP is already personal: its target is each user’s own history.

## 10. More candidates did not change the result

RQ4: in the interim report I saw that only about 6 percent of the tail movies users watched later were among the 100 candidates. So I expected that a larger candidate list would help. On the left: with 200 and 500 candidates, BPR-MF retrieves many more of these movies, up to one third. But on the right: the tail share of CP’s final lists stays at about 9.4 percent. The trade-off curves are on top of each other. The reason: CP does not try to show as many tail movies as possible. It tries to match each user’s own tail share, and this target can already be reached with 100 candidates. It also picks the tail movies with the best scores, and those are already in the top 100. So the candidate list is not the bottleneck for CP.

## 11. Extra checks

I also checked how solid these results are. First, I repeated everything with five different training seeds. The picture is the same: CP loses about 7 percent NDCG and cuts miscalibration by about three quarters. Second, I tried a target from only the last 20 movies, because tastes change over time. It was worse in all five seeds: the lists were 26 percent farther from what users watched next. Third, the accuracy budget: a 5 percent loss on validation became about 7 percent on test, so if a strict limit is needed, we should use 2 percent on validation. Fourth, user groups: CP helps light, medium and heavy users. The share of users who get at least one tail movie grows from about one in six to more than half. The accuracy cost is small for light users and larger for heavy users.

## 12. Re-ranking helps; personal weights do not

To sum up. RQ1: BPR-MF has a strong popularity bias. RQ2: calibrated re-ranking doubles the tail share and cuts miscalibration by 60 percent, for a 5.5 percent NDCG loss. RQ3, my extension: giving groups or users their own lambda did not beat one lambda. This is a negative result, but a useful one: it shows that CP is already personal through its target, and that the cost of the correction is the same for everyone. RQ4: more candidates do not change what CP reaches. The main limits are one dataset and one base model; a stronger model like LightGCN and a second dataset are the natural next steps. All code, results and the demo are in the GitHub repository. Thank you, I am happy to take questions.
