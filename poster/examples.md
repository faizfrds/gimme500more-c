# Poster examples: LLM few-shot snippets (qwen3:8b)

Source: `data/aug/llm_fewshot_500.csv`. Random picks use `random_state=0`. Overlap is word-level Jaccard
(lowercased `\w+` tokens) between a snippet and each real example shown in its own prompt; the highest is reported.

## Business

### 3 random generated snippets

- `llm_fewshot_2_90`: UK Telecom Firm Acquires German Broadband Provider British Telecom Group Ltd. announced it has agreed to acquire Deutsche Broadband GmbH for €1.2 billion, expanding its European footprint in the fiber-optic market.
- `llm_fewshot_2_255`: Nippon Steel to Acquire Isuza for \$1.2B Japan's Nippon Steel Corp. has agreed to acquire Isuza Corp., a leading manufacturer of industrial equipment, in a deal valued at \$1.2 billion, aiming to strengthen its position in the Asian manufacturing sector.
- `llm_fewshot_2_284`: Singapore Developers Target 10% Rise in High-Rise Sales Developers in Singapore reported a 10% surge in high-rise apartment sales during the first quarter, driven by low interest rates and renewed investor confidence in the city-state's property market.

### 2 snippets that overlap most with their prompt examples

**`llm_fewshot_2_61`, Jaccard 0.274**

- Generated: Home Depot Reports Stronger Than Expected Q2 Earnings Home Depot Inc. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=HD.N target=/stocks/quickinfo/fullquote"&gt;HD.N&lt;/A&gt; announced stronger-than-expected second-quarter earnings, driven by increased home improvement spending and a surge in DIY projects across the U.S.
- Real (`train_1604`): Hurricane Charley Tears Into Outback  NEW YORK (Reuters) - Outback Steakhouse Inc. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticker=OSI.N target=/stocks/quickinfo/fullquote"&gt;OSI.N&lt;/A&gt; on  Tuesday said it lost about 130 operating days and up to \$2  million in revenue because it had to close some restaurants in  the South due to Hurricane Charley.

**`llm_fewshot_2_268`, Jaccard 0.261**

- Generated: Eli Lilly Faces Class Action Over Pricing Practices A group of U.S. investors has filed a class action lawsuit against Eli Lilly & Co., alleging the company engaged in misleading pricing practices during its 2004 fiscal year.
- Real (`train_72766`): Elan settles suit and SEC probe Pharmaceutical company Elan has announced a settlement of the class action suit filed by shareholders against the company in early 2002 in relation to its accounting practices.

## Sci/Tech

### 3 random generated snippets

- `llm_fewshot_3_90`: UK Launches National Linux Initiative The UK government announced a plan to transition 20% of its public sector computers to Linux-based systems by 2006, citing cost savings and enhanced security.
- `llm_fewshot_3_255`: Fujitsu Launches New Linux-Based Server OS Fujitsu Ltd. announced the release of its new Linux-based server operating system, designed to enhance performance and security for enterprise data centers in Asia.
- `llm_fewshot_3_284`: Samsung Files Patent Infringement Claim Against HTC In Asia South Korean electronics giant Samsung has filed a patent infringement lawsuit against Taiwanese manufacturer HTC in a Hong Kong court, alleging unauthorized use of its mobile phone technology.

### 2 snippets that overlap most with their prompt examples

**`llm_fewshot_3_64`, Jaccard 0.163**

- Generated: Canadian Satellite Launch Delayed Canada's Space Agency announced a two-week delay in the launch of its new Earth observation satellite due to technical issues with the rocket's guidance system.
- Real (`train_17916`): F5 Networks to introduce next-gen traffic manager F5 Networks will announce its new switch next week, part of efforts to broaden its reach in the market.

**`llm_fewshot_3_471`, Jaccard 0.158**

- Generated: Fujitsu Launches New Portable DVD Player in Japan Fujitsu Ltd. has introduced a compact portable DVD player tailored for the Japanese market, featuring a high-resolution screen and built-in battery life of up to 6 hours.
- Real (`train_8729`): Samsung unveils new display technologies Samsung Electronics Co., Ltd. has developed a new LCD (liquid crystal display) technology that builds a touch screen into the display, a development that could lead to thinner and cheaper display panels for mobile phones, the company said Tuesday.

