I am building a restraunt order management AI agent using langgraph

i will explain you very clearly what i want and what is the architechture. i will also explain you the nodes, the states and the edges

in the end, i'll give you test cases to simulate and to tell me wheather they pass or not

The rough plan is as follows:
There will be a user, when the code runs, the user will give an order. This will be taken as an input which i will type

this order should go to the LLM. the order as of now will contain dish and the required quantity. for simplicity for now we will limit the order to one particular dish and whatever quantity the user wants, the LLM will have to extract the order dish name and the quantity from the user input

if the user is unrealated to food ordering the LLM should not process that and tell the user same thing that it is the AI agent of food ordering and not a general purpose LLM.

once the LLM has order dish and quantity
it will send that to a node called order_confirm
the task of this order_confirm to look at the menu(i'll give you the menu later in this prompt) 
then this node will decide one of 3 cases:
1. order is available
2. order is partially available (quantity is not sufficient)
3. order is not available at all(dish being not is the menu or quantity available)

it will put this in the status of the State(i will tell you the exact Langraph state as well)

once the LLM recieved this 
if the status is confirmed (full available), it should call another node called cook
if the stateus is partail or not available it should again ask the user to decide
the user can either place a new order or can confirm if he wants to go ahead with the partail order
this order retries will be limited to 3 attempts
meaning if the user is not satisfied after 3 attempts, the system will come to the END node

Now when the cook node is called there can be 2 cases
1. either the cook is done then the status will be ready 
2. and if the fails (we can use a probability function) give 40% chance of fail and 60% chance of successs

if the cook fails , there should be 1 more attempt allowed for the cook to succeed. even after that try he fails, then LLM should issue a apology and refund to the user and come to END node

if the cook succeeds then the next node should be called. which is serve.

similar to cook this also has 2 cases

if the serve fails , there should be 1 more attempt allowed for the serve to succeed. even after that try he fails, then LLM should issue a apology and refund to the user and come to END node

if the Serve succeeds the status shoild become complete and the LLm should isssue a message to the user saying your order is complete if serve fails then cook should be recalled 1 more time to retry

note that if cook has exhausted its retry attempts then it should not cook again LLM should issue apology and come to END state

Now the state of langgraph:

there should be an annoated message bwtween tha user and the LLM

there should be order details
dish name as str
required quantity as int
available quantity as int
order_confirm will write the available quantity by reading the menu
llm should get to know the order order confirm status by reading the state 
if a dish is not available in the menu
the order_confirm should write 0 as available quantity 

then there will be status 
each node will update the status as specified in the above rules
then order retry attempts which are 3
cook retry attempt whicha are 2
serve retry attempts which are 2
each time a failure occurs andn a node is retring it should decrement the counter.
if any retry counter becomes 0, it means it is over/exhausted. LLM should understand wheather it has to give a retry or issue apology by reading this counter 

in the end there should be final result wheather the order was competed or not with a reson

menu:
burger - 10
pizza - 20
momos - 20

write the code and ask if there are open questions from your side then ask i will give you some test scenerio to test later on


TC1:
a user ask an unrelated question
then he asks something which is partaial
then he rejects the partial and wants to order again
he orders dish which is not available
expected - END due to order retry

TC2:
user places an order that can be available
cook fails once
cook retries
serve fails
cook called again
cook suceeds
serve succeeds
overall success


TC3:
user places order which is partially available
doesnt want partial
orders something fully available
cook fails
makes again succeeds
serve fails
cook retry passes
serve fails
cook is not called again as retries are over
overall fails