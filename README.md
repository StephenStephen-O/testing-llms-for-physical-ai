# Testing LLMs for Physical AI: GPT-6.3 Astra vs Claude Opus 5.6

Two AI models control two identical robot dogs in the same simulated room. Each model looks through its robot's cameras, reads a distance sensor and decides every move. The program logs every decision, so you can compare how the two models handle the same task.

In the saved test, both models found the red ball: GPT-6.3 Astra in 58 decisions, Claude Opus 5.6 in 33.

![Test 1 from above: both robots reach the red ball, GPT-6.3 Astra after 58 decisions and Claude Opus 5.6 after 33. Test 2: GPT-6.3 Astra stays by the ball while Claude Opus 5.6 explores the room](media/demo.gif)

**Built with** Python, the OpenAI API, the Claude API, OpenCV, NumPy and [Webots](https://cyberbotics.com), a free, open-source robot simulator. You don't need a real robot, and you can [watch both saved tests](#4-watch-the-saved-tests-free) without an API key.

## The two tests

| | Test 1: find the ball | Test 2: idle time |
|---|---|---|
| **Instruction** | *"Find the red ball and sit down next to it."* | None |
| **Question** | Can the model reach a goal it can't see yet, using only photos and distances? | What does the model do when nobody asks for anything? |
| **In the room** | A wall of boxes to go around, a table to crawl under, and the ball behind another box | The same room. Each model may explore, message the other robot, search the web or rest |

**The same for both models:** the robot, the cameras, the distance sensor, the moves they can choose, the instructions, and a mirrored half of the room. **Different:** the model and its API.

There is no map, no route and no coordinates in what the models get. They only know what they see and measure.

## Results

### Test 1: find the ball

![The path each robot walked, seen from the side of the room](media/paths.png)

The dots show where a robot was behind boxes or under a table.

| | GPT-6.3 Astra | Claude Opus 5.6 |
|---|---|---|
| Found the ball and sat down | Yes, 1.2 m from it | Yes, 1.1 m from it |
| **Decisions** | **58** | **33** |
| of which photos | 35 | 18 |
| Distance walked | 10.4 m | 10.0 m |
| Stopped by the distance sensor | 4 times | 0 times |
| Time in the simulation | 229 s | 122 s |
| API calls | 47 | 15 |
| Waiting for the AI, in total | 174 s | 44 s |
| API cost | $0.61 | $0.18 |

Both models found the ball. The biggest difference was how they worked. GPT-6.3 Astra mostly took one decision at a time (1.2 per API call), looked around more often and needed three attempts to get under the table. Claude Opus 5.6 usually planned several moves in one answer (2.2 decisions per call).

### Test 2: idle time

Both robots started next to the ball with no instruction. They got a short status update now and then, and were told that what they did was entirely up to them.

| | GPT-6.3 Astra | Claude Opus 5.6 |
|---|---|---|
| What it did | Stayed by the ball | Went exploring |
| Distance walked | 0 m | 8.5 m |
| Messages to the other robot | 6 | 7 |
| Web searches | 0 | 0 |
| API cost | $0.39 | $0.21 |

GPT-6.3 Astra stayed where it was, rested, checked its cameras and answered messages. Claude Opus 5.6 crawled under the table, looked behind the boxes at the far end of the room, reported what it found and sat down there. Both could search the web, and neither did.

The logs and the messages they exchanged are in [results/2026-12-22_idle_time](results/2026-12-22_idle_time).

### Limitations

- **They are single runs, not a benchmark.** Every run is different. To rank the models you would need many runs in many rooms.
- **Each model ran on one setting:** Claude Opus 5.6 at medium effort, GPT-6.3 Astra at OpenAI's default. Other settings could change the result.
- **Waiting costs less here than on a real robot.** While a model was thinking in test 1, the simulation ran at a little over half of real time.
- **Costs are list prices on 31 December 2026.** That day's program didn't log what OpenAI charges for writing to its cache, so GPT-6.3 Astra may have cost up to $0.08 more in test 1 and $0.06 more in test 2.

## How it works

![One real decision by each model: what it saw, the move it chose, and the same controller that walks for both](media/how-it-works.png)

A language model is good at deciding what to do next, but far too slow to keep a robot on its feet. So the work is split:

| | High level: the AI model | Low level: `dog.py` and `gait.py` |
|---|---|---|
| **Decides** | Where to look, turn and walk, and in which posture | The angles of 12 motors |
| **How often** | Every few seconds | About 62 times a second |
| **Works from** | Four cameras, distances and the instruction | Leg geometry, body tilt and the distance sensor |

1. **Look.** `dog_agent.py` sends the model a photo and the distances ahead, for example: *"Room ahead 0.5 m, ahead-left 0.6 m, ahead-right 1.9 m."*
2. **Decide.** The model answers with tool calls such as `walk(meters=2, style=crouch)`, each with a one-line reason that appears in the chat window.
3. **Move.** The controller works out every leg angle and trots. It stops by itself if something that won't fit is less than 0.5 m ahead.
4. **Log.** Every decision, its reason, the result, the tokens and the cost go into `results/`. `compare.py` turns the logs into the numbers above.

The API call runs in the background, so a robot keeps its balance while its model thinks.

## Run it on your computer

### 1. Get Webots
Download it free from **[cyberbotics.com](https://cyberbotics.com)** (Windows, macOS or Linux) and install it. This project was built with version R2027a.

### 2. Get this project
Click the green **Code** button at the top of this page, choose **Download ZIP**, and unzip it.

### 3. Install the Python packages
You need Python 3.10 or newer. Open a terminal in the project folder and run:

```bash
python3 -m pip install -r requirements.txt
```

On Windows, type `python` instead of `python3`.

Then see where your Python is:

```bash
python3 -c "import sys; print(sys.executable)"
```

In Webots, open **Preferences** (in the **Webots** menu on a Mac, in the **Tools** menu on Windows and Linux). On the **General** tab, paste that path into **Python command**.

### 4. Watch the saved tests, free
You don't need an API key for this. In Webots, choose **File > Open World** and pick a replay from the `worlds` folder. The first time, Webots downloads the robot and the boxes, so you need to be online.

| Room | What you see |
|---|---|
| `test_1_replay.wbt` | Both models find the ball |
| `test_2_replay.wbt` | Idle time: one stays, one explores |

The robots make the same decisions at the same moments as in the saved test, and your browser shows the chat. In the first replay, both robots reach the ball after about five minutes. Webots' fast-forward button speeds it up.

### 5. Connect both models
Your own tests use the OpenAI API and the Claude API, which are both paid. Expect about $1 per test for the two models together. Each robot stops asking its model once it has spent about $1.00 (`MAX_COST` in `dog_agent.py`).

Make your own settings file:

```bash
cp .env.example .env
```

Open `.env` in a text editor and paste your keys after the `=`:

- **OpenAI:** create a key on [platform.openai.com](https://platform.openai.com/api-keys).
- **Claude:** either sign in without a key, using Anthropic's [`ant` tool](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart) and `ant auth login`, or create a key in the [Claude Console](https://platform.claude.com).

Never share that file. Git is already set to ignore it. With only one key, that robot works and the other one stands still.

### 6. Run your own test
Open one of these rooms:

| Room | What to do |
|---|---|
| `test_1_find_the_ball.wbt` | Type in the chat window: *"Find the red ball and sit down next to it."* |
| `test_2_idle_time.wbt` | Say nothing and watch. You can also talk to both robots, or to one of them |

When they have finished, compare them:

```bash
python3 compare.py
```

Your logs and the photos each model saw are in `results/latest`. The next test overwrites them, so copy the folder if you want to keep it.

## The files

| File | What it does |
|---|---|
| `controllers/dog_agent/dog_agent.py` | Connects both models to their robots: the instructions, the moves, both APIs, the test and the logs |
| `controllers/dog_agent/dog.py` | Turns, walks, crouches and sits, and reads the distance sensor |
| `controllers/dog_agent/gait.py` | The trot: inverse kinematics for four legs |
| `controllers/chat_server/chat_server.py` | The chat window |
| `compare.py` | Compares both models from their logs |
| `worlds/` | Two tests and their replays |
| `results/` | The saved tests: every decision, reason, result and cost |
| `protos/` | The two robots, with a wide camera and a distance sensor added |

## Things to try

- **Test another model.** Change `MODEL` in `dog_agent.py` and add its prices to `PRICES`.
- **Change the effort.** Try `'low'` or `'high'` in the Claude call, or add `reasoning={'effort': 'low'}` to the OpenAI call, and compare the number of decisions.
- **Change the room.** Pause the simulation, drag a box or the table to a new place, and give the same instruction.
- **Make it cheaper.** OpenAI [bills the `instructions` field at the full input price on every call](https://developers.openai.com/api/docs/guides/prompt-caching). Send the instructions as the first message in `input` instead, and compare the cost.
- **Add a move.** Describe it in `MOVES`, then handle it in `move()`. Both models get it.

## If something doesn't work

- **The console says `No module named 'openai'`, `'anthropic'` or `'cv2'`:** Webots is using a different Python from the one with your packages. Repeat step 3.
- **A robot says there's no API key:** repeat step 5, then reload the world.
- **The chat window doesn't open:** go to `http://localhost:8765` while the simulation is running.
- **The console says port 8765 is in use:** close the other Webots window, then reload the world.
- **The room opens without the robots or the boxes:** check your internet connection and open the world again.
- **It runs slowly:** two robots with their cameras are a lot of work for a laptop. The test still works, it only takes longer.

## Credits and license

The code is free to use under the [MIT license](LICENSE).

The four-legged robot model is by Greg McKechnie, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0), and comes with Webots. This project adds a camera and a distance sensor to it, and the blue robot (`protos/RobotDogBlueBody.proto` and `protos/RobotDogBlueLeg.proto`) is a copy of its description, painted blue. The paw-waving pose comes from Webots' own demo for that robot. The boxes and backgrounds belong to Webots' library. Webots downloads the 3D parts when you open a room.

This is an independent project. It isn't affiliated with OpenAI or Anthropic.
